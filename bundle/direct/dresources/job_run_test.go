package dresources

import (
	"context"
	"encoding/json"
	"sync/atomic"
	"testing"
	"time"

	"github.com/databricks/cli/libs/testserver"
	"github.com/databricks/databricks-sdk-go"
	"github.com/databricks/databricks-sdk-go/service/jobs"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// testIdentity is what the framework attaches on a first create.
var testIdentity = CreateIdentity{
	Deployment:  "/Workspace/Users/me/.bundle/mybundle/default",
	ResourceKey: "resources.job_runs.nightly",
}

func tokenFor(t *testing.T, identity CreateIdentity, state *JobRunState) string {
	t.Helper()
	token, err := idempotencyToken(identity, state)
	require.NoError(t, err)
	return token
}

func TestIdempotencyTokenIsStableHex(t *testing.T) {
	run := jobs.RunNow{JobId: 123, JobParameters: map[string]string{"env": "prod"}}

	got := tokenFor(t, testIdentity, &JobRunState{RunNow: run})

	// hex SHA-256 is always 64 lowercase hex chars (the Jobs API maximum).
	assert.Regexp(t, "^[0-9a-f]{64}$", got)

	// Deterministic: the same config yields the same token, so a retry dedupes.
	assert.Equal(t, got, tokenFor(t, testIdentity, &JobRunState{RunNow: run}))
}

func TestIdempotencyTokenIgnoresPresetToken(t *testing.T) {
	base := tokenFor(t, testIdentity, &JobRunState{RunNow: jobs.RunNow{JobId: 123}})
	preset := tokenFor(t, testIdentity, &JobRunState{RunNow: jobs.RunNow{JobId: 123, IdempotencyToken: "user-supplied"}})

	// The token is cleared before hashing, so a preset value cannot change it.
	assert.Equal(t, base, preset)
}

func TestIdempotencyTokenChangesWithConfig(t *testing.T) {
	dev := tokenFor(t, testIdentity, &JobRunState{RunNow: jobs.RunNow{JobId: 123, JobParameters: map[string]string{"env": "dev"}}})
	prod := tokenFor(t, testIdentity, &JobRunState{RunNow: jobs.RunNow{JobId: 123, JobParameters: map[string]string{"env": "prod"}}})
	otherJob := tokenFor(t, testIdentity, &JobRunState{RunNow: jobs.RunNow{JobId: 456}})

	assert.NotEqual(t, dev, prod)     // different params --> different token
	assert.NotEqual(t, dev, otherJob) // different job_id --> different token
}

func TestIdempotencyTokenChangesWithRerunToken(t *testing.T) {
	run := jobs.RunNow{JobId: 123}

	base := tokenFor(t, testIdentity, &JobRunState{RunNow: run})
	bumped := tokenFor(t, testIdentity, &JobRunState{RunNow: run, RerunToken: "v2"})
	bumpedAgain := tokenFor(t, testIdentity, &JobRunState{RunNow: run, RerunToken: "v2"})

	assert.NotEqual(t, base, bumped)     // changing rerun_token forces a new run
	assert.Equal(t, bumped, bumpedAgain) // the same rerun_token value stays stable
}

func TestIdempotencyTokenChangesWithIdentity(t *testing.T) {
	state := &JobRunState{RunNow: jobs.RunNow{JobId: 123}}

	base := tokenFor(t, testIdentity, state)

	otherKey := testIdentity
	otherKey.ResourceKey = "resources.job_runs.other"
	otherDeployment := testIdentity
	otherDeployment.Deployment = "/Workspace/Users/me/.bundle/mybundle/prod"

	// The identity keeps identical config apart across resource keys and across
	// deployments sharing a workspace.
	assert.NotEqual(t, base, tokenFor(t, otherKey, state))
	assert.NotEqual(t, base, tokenFor(t, otherDeployment, state))
}

func TestIdempotencyTokenRotatesWithPriorID(t *testing.T) {
	state := &JobRunState{RunNow: jobs.RunNow{JobId: 123}}
	recreate := testIdentity
	recreate.PriorID = "555"

	base := tokenFor(t, testIdentity, state)
	rotated := tokenFor(t, recreate, state)

	// Re-creating a vanished run rotates the token off the tombstoned one...
	assert.NotEqual(t, base, rotated)
	// ...but stays deterministic so a retry dedupes onto the fresh run.
	assert.Equal(t, rotated, tokenFor(t, recreate, state))
}

// jobRunClientFor returns a client talking to server. Call it after the test
// registers its own handlers: first registration wins, so the defaults added here
// only fill the gaps.
func jobRunClientFor(t *testing.T, server *testserver.Server) *databricks.WorkspaceClient {
	t.Helper()
	testserver.AddDefaultHandlers(server)

	client, err := databricks.NewWorkspaceClient(&databricks.Config{
		Host:  server.URL,
		Token: "testtoken",
	})
	require.NoError(t, err)
	return client
}

// fakeRunNow models the run-now deduplication the Jobs API does: a token already
// spent on a run returns that same run instead of starting a new one.
type fakeRunNow struct {
	// spent maps an already-used idempotency token to the run it triggered. It is
	// fixed at construction, so the handler reads it without locking.
	spent map[string]int64

	// nextRunID is the id given to the next run this fake starts.
	nextRunID atomic.Int64

	// calls counts run-now requests, so a test can tell a dedupe from a second
	// trigger.
	calls atomic.Int64
}

func (f *fakeRunNow) client(t *testing.T) *databricks.WorkspaceClient {
	t.Helper()
	server := testserver.New(t)
	server.Handle("POST", "/api/2.2/jobs/run-now", func(req testserver.Request) any {
		var body jobs.RunNow
		require.NoError(t, json.Unmarshal(req.Body, &body))
		f.calls.Add(1)

		if runID, ok := f.spent[body.IdempotencyToken]; ok {
			return jobs.RunNowResponse{RunId: runID}
		}
		return jobs.RunNowResponse{RunId: f.nextRunID.Add(1)}
	})
	return jobRunClientFor(t, server)
}

func createTestRun(t *testing.T, fake *fakeRunNow, state *JobRunState) (string, error) {
	t.Helper()
	ctx := WithCreateIdentity(t.Context(), testIdentity)
	id, _, err := (&ResourceJobRun{}).New(fake.client(t)).DoCreate(ctx, state)
	return id, err
}

func TestJobRunCreateRequiresIdentity(t *testing.T) {
	r := (&ResourceJobRun{}).New((&fakeRunNow{}).client(t))

	// The framework always sets one, so its absence is a wiring bug and errors.
	_, _, err := r.DoCreate(t.Context(), &JobRunState{RunNow: jobs.RunNow{JobId: 123}})
	require.ErrorContains(t, err, "without a create identity")
}

func TestJobRunCreateStartsAFreshRun(t *testing.T) {
	fake := &fakeRunNow{}

	id, err := createTestRun(t, fake, &JobRunState{RunNow: jobs.RunNow{JobId: 456}})

	// No token was spent, so run-now starts a run.
	require.NoError(t, err)
	assert.Equal(t, "1", id)
	assert.Equal(t, int64(1), fake.calls.Load())
}

func TestJobRunCreateRejoinsTheRunItAlreadyTriggered(t *testing.T) {
	state := &JobRunState{RunNow: jobs.RunNow{JobId: 456}}
	const triggered = int64(111)
	fake := &fakeRunNow{spent: map[string]int64{tokenFor(t, testIdentity, state): triggered}}

	id, err := createTestRun(t, fake, state)

	// A deploy that crashed before recording the id rejoins its own run on retry
	// instead of triggering a second one.
	require.NoError(t, err)
	assert.Equal(t, "111", id)
	assert.Equal(t, int64(1), fake.calls.Load())
}

// jobRunServer returns a client whose runs/get is the given handler, so a wait can
// be driven without a real run.
func jobRunServer(t *testing.T, getRun testserver.HandlerFunc) *databricks.WorkspaceClient {
	t.Helper()
	server := testserver.New(t)
	server.Handle("GET", "/api/2.2/jobs/runs/get", getRun)
	return jobRunClientFor(t, server)
}

// The Jobs API reports the run page in the legacy fragment form; errors and
// progress lines carry the path form it converts to.
const (
	testRunPageURL  = "https://myworkspace.databricks.test/?o=900800700600#job/456/run/123"
	testRunPageLink = "run page: https://myworkspace.databricks.test/jobs/456/runs/123?o=900800700600"
)

// jobRunClient returns a client whose GetRun always reports the given run state.
func jobRunClient(t *testing.T, state *jobs.RunState) *databricks.WorkspaceClient {
	t.Helper()
	return jobRunServer(t, func(req testserver.Request) any {
		return jobs.Run{RunId: 123, JobId: 456, State: state, RunPageUrl: testRunPageURL}
	})
}

// waitForTestRun drives the framework hook, so it covers parsing the id the
// framework hands back from DoCreate along with the wait itself.
func waitForTestRun(t *testing.T, ctx context.Context, client *databricks.WorkspaceClient) (*JobRunRemote, error) {
	t.Helper()
	r := (&ResourceJobRun{}).New(client)
	return r.WaitAfterCreate(ctx, "123", &JobRunState{})
}

func TestJobRunWaitSucceeds(t *testing.T) {
	client := jobRunClient(t, &jobs.RunState{
		LifeCycleState: jobs.RunLifeCycleStateTerminated,
		ResultState:    jobs.RunResultStateSuccess,
	})

	remote, err := waitForTestRun(t, t.Context(), client)

	require.NoError(t, err)
	require.NotNil(t, remote.State)
	assert.Equal(t, jobs.RunResultStateSuccess, remote.State.ResultState)
}

func TestJobRunWaitFailsOnFailedResult(t *testing.T) {
	client := jobRunClient(t, &jobs.RunState{
		LifeCycleState: jobs.RunLifeCycleStateTerminated,
		ResultState:    jobs.RunResultStateFailed,
		StateMessage:   "task failed",
	})

	_, err := waitForTestRun(t, t.Context(), client)

	// Only SUCCESS completes the deploy; a FAILED result fails it.
	require.ErrorContains(t, err, "did not succeed: FAILED: task failed")
}

func TestJobRunWaitReportsFailedTask(t *testing.T) {
	failed := &jobs.RunState{
		LifeCycleState: jobs.RunLifeCycleStateTerminated,
		ResultState:    jobs.RunResultStateFailed,
	}
	server := testserver.New(t)
	server.Handle("GET", "/api/2.2/jobs/runs/get", func(req testserver.Request) any {
		return jobs.Run{
			RunId: 123,
			JobId: 456,
			State: failed,
			Tasks: []jobs.RunTask{
				{TaskKey: "ok", RunId: 998, State: &jobs.RunState{
					LifeCycleState: jobs.RunLifeCycleStateTerminated,
					ResultState:    jobs.RunResultStateSuccess,
				}},
				{TaskKey: "main", RunId: 999, State: failed},
			},
		}
	})
	server.Handle("GET", "/api/2.2/jobs/runs/get-output", func(req testserver.Request) any {
		return jobs.RunOutput{Error: "notebook not found"}
	})

	_, err := waitForTestRun(t, t.Context(), jobRunClientFor(t, server))

	// The error names the failing task and the message it reported, and leaves out
	// the tasks that did not fail.
	require.ErrorContains(t, err, `task "main": notebook not found`)
	assert.NotContains(t, err.Error(), `task "ok"`)
}

func TestJobRunWaitFailsOnSkipped(t *testing.T) {
	// A skipped run has no result_state, so the lifecycle state is reported.
	client := jobRunClient(t, &jobs.RunState{
		LifeCycleState: jobs.RunLifeCycleStateSkipped,
	})

	_, err := waitForTestRun(t, t.Context(), client)

	require.ErrorContains(t, err, "did not succeed: SKIPPED")
}

func TestJobRunWaitFailsOnInternalError(t *testing.T) {
	client := jobRunClient(t, &jobs.RunState{
		LifeCycleState: jobs.RunLifeCycleStateInternalError,
	})

	_, err := waitForTestRun(t, t.Context(), client)

	require.ErrorContains(t, err, "run did not succeed: INTERNAL_ERROR")
	require.ErrorContains(t, err, testRunPageLink)
}

// A real workspace reports a run whose task failed as INTERNAL_ERROR in the
// deprecated life_cycle_state, which the SDK waiter halts on with an error of its
// own. The failing task still has to be named.
func TestJobRunWaitReportsFailedTaskOfInternalErrorRun(t *testing.T) {
	server := testserver.New(t)
	server.Handle("GET", "/api/2.2/jobs/runs/get", func(req testserver.Request) any {
		return jobs.Run{
			RunId:      123,
			JobId:      456,
			RunPageUrl: testRunPageURL,
			State: &jobs.RunState{
				LifeCycleState: jobs.RunLifeCycleStateInternalError,
				ResultState:    jobs.RunResultStateFailed,
				StateMessage:   "Task main failed with message: Workload failed, see run output for details.",
			},
			Tasks: []jobs.RunTask{
				{TaskKey: "main", RunId: 999, State: &jobs.RunState{
					LifeCycleState: jobs.RunLifeCycleStateTerminated,
					ResultState:    jobs.RunResultStateFailed,
				}},
			},
		}
	})
	server.Handle("GET", "/api/2.2/jobs/runs/get-output", func(req testserver.Request) any {
		return jobs.RunOutput{Error: "RuntimeError: intentional failure"}
	})

	_, err := waitForTestRun(t, t.Context(), jobRunClientFor(t, server))

	require.ErrorContains(t, err, "run did not succeed: FAILED")
	require.ErrorContains(t, err, `task "main": RuntimeError: intentional failure`)
	require.ErrorContains(t, err, testRunPageLink)
}

func TestJobRunWaitReportsOnlyTheLastAttemptOfATask(t *testing.T) {
	failed := &jobs.RunState{
		LifeCycleState: jobs.RunLifeCycleStateTerminated,
		ResultState:    jobs.RunResultStateFailed,
	}
	server := testserver.New(t)
	server.Handle("GET", "/api/2.2/jobs/runs/get", func(req testserver.Request) any {
		return jobs.Run{
			RunId: 123,
			JobId: 456,
			State: failed,
			Tasks: []jobs.RunTask{
				{TaskKey: "main", RunId: 998, AttemptNumber: 0, State: failed},
				{TaskKey: "main", RunId: 999, AttemptNumber: 1, State: failed},
			},
		}
	})
	server.Handle("GET", "/api/2.2/jobs/runs/get-output", func(req testserver.Request) any {
		return jobs.RunOutput{Error: "output of run " + req.URL.Query().Get("run_id")}
	})

	_, err := waitForTestRun(t, t.Context(), jobRunClientFor(t, server))

	// The Jobs API reports a retried task once per attempt; only the last one says
	// how the run ended up.
	require.ErrorContains(t, err, `task "main": output of run 999`)
	assert.NotContains(t, err.Error(), "output of run 998")
}

func TestJobRunWaitAbandonedLinksTheRun(t *testing.T) {
	client := jobRunClient(t, &jobs.RunState{LifeCycleState: jobs.RunLifeCycleStateRunning})

	ctx, cancel := context.WithTimeout(t.Context(), time.Millisecond)
	defer cancel()

	_, err := waitForTestRun(t, ctx, client)

	// The run keeps going, so the error links to it and names the interrupt rather
	// than the 24h bound.
	require.ErrorContains(t, err, "interrupted while waiting for the run to finish")
	require.ErrorContains(t, err, testRunPageLink)
}

// After an abandoned wait the next deploy triggers no second run: it reads this
// one, so a reference to the outcome resolves to an empty string.
func TestJobRunReadOfUnfinishedRunReportsNoResult(t *testing.T) {
	client := jobRunClient(t, &jobs.RunState{LifeCycleState: jobs.RunLifeCycleStateRunning})

	remote, err := (&ResourceJobRun{}).New(client).DoRead(t.Context(), "123")

	require.NoError(t, err)
	require.NotNil(t, remote.State)
	assert.Equal(t, jobs.RunLifeCycleStateRunning, remote.State.LifeCycleState)
	assert.Empty(t, remote.State.ResultState)
}

// Reporting RUNNING for the first two polls exercises the poll loop; the other
// tests stub an already-terminal state.
func TestJobRunWaitPollsUntilTerminal(t *testing.T) {
	var gets atomic.Int32
	client := jobRunServer(t, func(req testserver.Request) any {
		if gets.Add(1) <= 2 {
			return jobs.Run{RunId: 123, JobId: 456, State: &jobs.RunState{
				LifeCycleState: jobs.RunLifeCycleStateRunning,
			}}
		}
		return jobs.Run{RunId: 123, JobId: 456, State: &jobs.RunState{
			LifeCycleState: jobs.RunLifeCycleStateTerminated,
			ResultState:    jobs.RunResultStateSuccess,
		}}
	})

	remote, err := waitForTestRun(t, t.Context(), client)
	require.NoError(t, err)

	// SUCCESS is only reachable by polling past the RUNNING reads.
	require.NotNil(t, remote.State)
	assert.Equal(t, jobs.RunResultStateSuccess, remote.State.ResultState)
	assert.Equal(t, int32(3), gets.Load(), "expected the wait to poll past both RUNNING reads")
}

// The token is only worth deriving if it stays usable, so a run must survive
// destroy and recreate whatever state it is in: deleting it reserves its token
// against any later run, and cancelling it settles it on CANCELED, which no
// deploy that dedupes onto it could ever complete.
func TestJobRunDeleteTouchesNothing(t *testing.T) {
	server := testserver.New(t)
	for _, path := range []string{"/api/2.2/jobs/runs/delete", "/api/2.2/jobs/runs/cancel"} {
		server.Handle("POST", path, func(req testserver.Request) any {
			assert.Fail(t, "DoDelete called "+path)
			return testserver.Response{}
		})
	}

	r := (&ResourceJobRun{}).New(jobRunClientFor(t, server))
	require.NoError(t, r.DoDelete(t.Context(), "123", &JobRunState{}))
}
