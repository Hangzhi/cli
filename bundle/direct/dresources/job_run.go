package dresources

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/databricks/cli/bundle/config/resources"
	"github.com/databricks/cli/bundle/run/progress"
	"github.com/databricks/cli/libs/cmdio"
	"github.com/databricks/cli/libs/log"
	"github.com/databricks/cli/libs/workspaceurls"
	"github.com/databricks/databricks-sdk-go"
	"github.com/databricks/databricks-sdk-go/marshal"
	"github.com/databricks/databricks-sdk-go/retries"
	"github.com/databricks/databricks-sdk-go/service/jobs"
)

// jobRunTimeout matches the timeout `bundle run` allows a run (bundle/run/job.go).
const jobRunTimeout = 24 * time.Hour

// JobRunState is what we persist for a triggered run: the RunNow request.
type JobRunState struct {
	jobs.RunNow

	// RerunToken folds into the idempotency token, so changing it recreates the
	// run. Bundle-only, never sent to the API.
	RerunToken string `json:"rerun_token,omitempty"`
}

func (s *JobRunState) UnmarshalJSON(b []byte) error {
	return marshal.Unmarshal(b, s)
}

func (s JobRunState) MarshalJSON() ([]byte, error) {
	return marshal.Marshal(s)
}

// JobRunRemote embeds RunNow so every StateType path is a valid RemoteType path
// (see TestRemoteSuperset), plus the run's output-only fields.
type JobRunRemote struct {
	jobs.RunNow

	// RerunToken is bundle-only. GetRun never reports it, so it stays empty here
	// and root ignore_remote_changes hides the drift against state.
	RerunToken string `json:"rerun_token,omitempty"`

	RunId      int64          `json:"run_id,omitempty"`
	RunName    string         `json:"run_name,omitempty"`
	State      *jobs.RunState `json:"state,omitempty"`
	RunPageUrl string         `json:"run_page_url,omitempty"`
	RunType    jobs.RunType   `json:"run_type,omitempty"`
}

// Custom marshaler needed because embedded RunNow's MarshalJSON would otherwise
// take over and drop the additional fields.
func (s *JobRunRemote) UnmarshalJSON(b []byte) error {
	return marshal.Unmarshal(b, s)
}

func (s JobRunRemote) MarshalJSON() ([]byte, error) {
	return marshal.Marshal(s)
}

type ResourceJobRun struct {
	client *databricks.WorkspaceClient
}

func (*ResourceJobRun) New(client *databricks.WorkspaceClient) *ResourceJobRun {
	return &ResourceJobRun{
		client: client,
	}
}

func (*ResourceJobRun) PrepareState(input *resources.JobRun) *JobRunState {
	return &JobRunState{
		RunNow:     input.RunNow,
		RerunToken: input.RerunToken,
	}
}

// makeJobRunRemote maps the GetRun response into the RunNow-shaped remote: GET
// nests the params under overriding_parameters and returns job_parameters as a
// list, so both are flattened back into RunNow.
func makeJobRunRemote(run *jobs.Run) *JobRunRemote {
	var overriding jobs.RunParameters
	if run.OverridingParameters != nil {
		overriding = *run.OverridingParameters
	}
	var jobParameters map[string]string
	if len(run.JobParameters) > 0 {
		jobParameters = make(map[string]string, len(run.JobParameters))
		for _, p := range run.JobParameters {
			jobParameters[p.Name] = p.Value
		}
	}
	return &JobRunRemote{
		RunNow: jobs.RunNow{
			JobId:             run.JobId,
			JobParameters:     jobParameters,
			DbtCommands:       overriding.DbtCommands,
			JarParams:         overriding.JarParams,
			NotebookParams:    overriding.NotebookParams,
			PipelineParams:    overriding.PipelineParams,
			PythonNamedParams: overriding.PythonNamedParams,
			PythonParams:      overriding.PythonParams,
			SparkSubmitParams: overriding.SparkSubmitParams,
			SqlParams:         overriding.SqlParams,
			// Request-only fields, listed so exhaustruct flags any new SDK field.
			IdempotencyToken:  "",
			Only:              nil,
			PerformanceTarget: "",
			Queue:             nil,
			ForceSendFields:   nil,
		},
		// Bundle-only; see its doc comment.
		RerunToken: "",
		RunId:      run.RunId,
		RunName:    run.RunName,
		State:      run.State,
		RunPageUrl: workspaceurls.JobRunPageURL(run.RunPageUrl),
		RunType:    run.RunType,
	}
}

// DoRead returns the run as GetRun reports it; a 404 lets the planner
// re-trigger. Root ignore_remote_changes suppresses remote drift, so a local
// config change is what recreates a run.
func (r *ResourceJobRun) DoRead(ctx context.Context, id string) (*JobRunRemote, error) {
	runID, err := parseRunID(id)
	if err != nil {
		return nil, err
	}
	// Assigned through a var to satisfy exhaustruct without listing every field.
	var req jobs.GetRunRequest
	req.RunId = runID
	run, err := r.client.Jobs.GetRun(ctx, req)
	if err != nil {
		return nil, err
	}
	return makeJobRunRemote(run), nil
}

// RemapState maps remote into the state shape for diffing. RerunToken is empty
// in remote; root ignore_remote_changes hides that drift.
func (*ResourceJobRun) RemapState(remote *JobRunRemote) *JobRunState {
	return &JobRunState{
		RunNow:     remote.RunNow,
		RerunToken: remote.RerunToken,
	}
}

func (r *ResourceJobRun) DoCreate(ctx context.Context, config *JobRunState) (string, *JobRunRemote, error) {
	// The framework always attaches an identity on create, so its absence is a
	// wiring bug rather than a user error.
	identity, ok := GetCreateIdentity(ctx)
	if !ok {
		return "", nil, errors.New("internal error: job_run created without a create identity")
	}
	token, err := idempotencyToken(identity, config)
	if err != nil {
		return "", nil, err
	}

	// Copy so the token reaches the API and stays out of state. The token makes a
	// deploy that fired run-now and then crashed before recording the id rejoin
	// that same run on retry, instead of triggering a second one.
	req := config.RunNow
	req.IdempotencyToken = token
	triggered, err := r.client.Jobs.RunNow(ctx, req)
	if err != nil {
		return "", nil, fmt.Errorf("triggering a run of job %d: %w", req.JobId, err)
	}
	// RunNow returns only the run id, so return a nil remote and let the framework
	// read it back via DoRead.
	return strconv.FormatInt(triggered.RunId, 10), nil, nil
}

// WaitAfterCreate blocks until the run finishes, so a resource referencing its
// output (e.g. state.result_state) sees a settled run. Only SUCCESS continues the deploy.
func (r *ResourceJobRun) WaitAfterCreate(ctx context.Context, id string, _ *JobRunState) (*JobRunRemote, error) {
	runID, err := parseRunID(id)
	if err != nil {
		return nil, err
	}

	// A run can take hours, so report progress like `bundle run` does. pageURL
	// outlives the poll so an abandoned wait can still link the run.
	var tracker progress.JobStateTracker
	var pageURL string
	// Polled here rather than through Jobs.WaitGetRunJobTerminatedOrSkipped: a run
	// whose task failed reports the deprecated life_cycle_state as INTERNAL_ERROR
	// (status.state is TERMINATED, termination code RUN_EXECUTION_ERROR), and the
	// SDK waiter halts on it with an error of its own, which hides the task that
	// failed.
	run, err := retries.Poll(ctx, jobRunTimeout, func() (*jobs.Run, *retries.Err) {
		var req jobs.GetRunRequest
		req.RunId = runID
		run, err := r.client.Jobs.GetRun(ctx, req)
		if err != nil {
			return nil, retries.Halt(err)
		}
		pageURL = cmp.Or(pageURL, run.RunPageUrl)
		logRunProgress(ctx, run, &tracker)
		if !runIsTerminal(run.State.LifeCycleState) {
			return nil, retries.Continues(run.State.StateMessage)
		}
		return run, nil
	})
	if err != nil {
		// The wait can end with the run still going (timeout, interrupt), so link
		// the run page: the next deploy triggers no second run, finished or not.
		if ctx.Err() != nil {
			// A cancelled context is reported as a timeout.
			return nil, fmt.Errorf("interrupted while waiting for the run to finish: %w%s", ctx.Err(), runPageLine(pageURL))
		}
		return nil, fmt.Errorf("%w%s", err, runPageLine(pageURL))
	}
	if run.State.ResultState != jobs.RunResultStateSuccess {
		return nil, r.runFailedError(ctx, run)
	}
	return makeJobRunRemote(run), nil
}

// runFailedError reports why the run did not succeed, naming each failed task
// and the error it reported.
func (r *ResourceJobRun) runFailedError(ctx context.Context, run *jobs.Run) error {
	outcome := string(run.State.ResultState)
	if outcome == "" {
		// A skipped run has no result_state; report the lifecycle state.
		outcome = string(run.State.LifeCycleState)
	}
	var msg strings.Builder
	// The framework already prefixes the resource key and the run id.
	fmt.Fprintf(&msg, "run did not succeed: %s", outcome)
	if run.State.StateMessage != "" {
		fmt.Fprintf(&msg, ": %s", run.State.StateMessage)
	}
	for _, task := range lastFailedAttempts(run.Tasks) {
		fmt.Fprintf(&msg, "\ntask %q: %s", task.TaskKey, r.taskError(ctx, task))
	}
	msg.WriteString(runPageLine(run.RunPageUrl))
	return errors.New(msg.String())
}

// lastFailedAttempts returns the failed tasks in the order the run reports them,
// one per task key: a task the Jobs API retried is reported once per attempt, and
// only its last one says how the run ended up.
func lastFailedAttempts(tasks []jobs.RunTask) []jobs.RunTask {
	latest := make(map[string]jobs.RunTask)
	var keys []string
	for _, task := range tasks {
		if !taskFailed(task) {
			continue
		}
		previous, seen := latest[task.TaskKey]
		if !seen {
			keys = append(keys, task.TaskKey)
		}
		if !seen || task.AttemptNumber > previous.AttemptNumber {
			latest[task.TaskKey] = task
		}
	}
	result := make([]jobs.RunTask, 0, len(keys))
	for _, key := range keys {
		result = append(result, latest[key])
	}
	return result
}

// taskFailed reports whether a task is a cause of the run's failure. A task left
// SKIPPED or UPSTREAM_FAILED never ran, so it has no error to report.
func taskFailed(task jobs.RunTask) bool {
	// State is deprecated in favour of Status, so it may be absent.
	if task.State == nil {
		return false
	}
	return task.State.LifeCycleState == jobs.RunLifeCycleStateInternalError ||
		task.State.ResultState == jobs.RunResultStateFailed ||
		task.State.ResultState == jobs.RunResultStateTimedout
}

// taskError returns the message the task reported, from the same place `bundle
// run` reads it. Only reached for a task taskFailed accepted, so State is set.
func (r *ResourceJobRun) taskError(ctx context.Context, task jobs.RunTask) string {
	var reported string
	output, err := r.client.Jobs.GetRunOutput(ctx, jobs.GetRunOutputRequest{RunId: task.RunId})
	if err != nil {
		log.Debugf(ctx, "could not read output of task %s: %v", task.TaskKey, err)
	} else {
		reported = output.Error
	}
	// Not every task type reports an error through GetRunOutput, so fall back to
	// what the run itself says about the task.
	return cmp.Or(reported, task.State.StateMessage, string(task.State.ResultState), string(task.State.LifeCycleState))
}

func runPageLine(rawURL string) string {
	if rawURL == "" {
		return ""
	}
	return "\nrun page: " + workspaceurls.JobRunPageURL(rawURL)
}

// logRunProgress logs every state change like `bundle run` does, but reports only
// the run page URL and the run's final state to the user: how many states a run
// passes through varies with how long its compute takes to start, so a deploy's
// output would not be reproducible.
func logRunProgress(ctx context.Context, run *jobs.Run, tracker *progress.JobStateTracker) {
	event, first := tracker.Poll(run)
	if event == nil {
		return
	}
	log.Info(ctx, event.String())
	if first && run.RunPageUrl != "" {
		line := "Run URL: " + workspaceurls.JobRunPageURL(run.RunPageUrl)
		log.Info(ctx, line)
		reportRunLine(ctx, run.RunId, line)
	}
	if runIsTerminal(run.State.LifeCycleState) {
		reportRunLine(ctx, run.RunId, event.String())
	}
}

// runIsTerminal reports whether a run is done, i.e. in a state the SDK waiter stops on.
func runIsTerminal(state jobs.RunLifeCycleState) bool {
	return state == jobs.RunLifeCycleStateTerminated ||
		state == jobs.RunLifeCycleStateSkipped ||
		state == jobs.RunLifeCycleStateInternalError
}

// reportRunLine names the run, since resources deploy concurrently onto one stream.
func reportRunLine(ctx context.Context, runID int64, msg string) {
	if cmdio.HasIO(ctx) {
		cmdio.LogString(ctx, fmt.Sprintf("job run %d: %s", runID, msg))
	}
}

// DoUpdate is intentionally not implemented: a run is immutable, so any config
// change recreates the resource as a fresh RunNow.

// DoDelete is a noop: a run is immutable history, so destroy and recreate leave
// it in place. That also keeps its idempotency_token usable, which the Jobs API
// rejects once the run it triggered is deleted. There is nothing to cancel
// either: a run whose wait was interrupted keeps going, and the error that ended
// the wait links its run page.
func (*ResourceJobRun) DoDelete(_ context.Context, _ string, _ *JobRunState) error {
	return nil
}

func parseRunID(id string) (int64, error) {
	result, err := strconv.ParseInt(id, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("internal error: run id is not integer: %q: %w", id, err)
	}
	return result, nil
}

// idempotencyToken hashes the create identity and the run config into a hex
// SHA-256 (64 chars, the Jobs API maximum). It is stable, so a retried create
// dedupes onto the same run; it changes with the config, so an edited run (or a
// bumped rerun_token) starts a new one; and the identity keeps identical configs
// apart across resource keys and deployments.
func idempotencyToken(identity CreateIdentity, state *JobRunState) (string, error) {
	toHash := *state
	// The token itself is not part of the identity being hashed.
	toHash.IdempotencyToken = ""
	canonical, err := json.Marshal(toHash)
	if err != nil {
		return "", err
	}

	h := sha256.New()
	// NUL separators keep adjacent parts from colliding on a shifted boundary.
	h.Write([]byte(identity.Deployment))
	h.Write([]byte{0})
	h.Write([]byte(identity.ResourceKey))
	h.Write([]byte{0})
	h.Write([]byte(identity.PriorID))
	h.Write([]byte{0})
	h.Write(canonical)
	return hex.EncodeToString(h.Sum(nil)), nil
}
