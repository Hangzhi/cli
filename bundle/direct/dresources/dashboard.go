package dresources

import (
	"context"
	"encoding/json"
	"fmt"
	"path"
	"slices"
	"strings"

	"github.com/databricks/cli/bundle/config/resources"
	"github.com/databricks/cli/bundle/deployplan"
	"github.com/databricks/cli/libs/structs/structpath"
	"github.com/databricks/cli/libs/utils"
	"github.com/databricks/databricks-sdk-go"
	"github.com/databricks/databricks-sdk-go/apierr"
	"github.com/databricks/databricks-sdk-go/marshal"
	"github.com/databricks/databricks-sdk-go/service/dashboards"
	"golang.org/x/sync/errgroup"
)

// Terraform implementation reference: https://github.com/databricks/terraform-provider-databricks/blob/main/dashboards/resource_dashboard.go
type ResourceDashboard struct {
	client *databricks.WorkspaceClient
}

// publishedEtagNever is the sentinel stored in PublishedEtag when the dashboard
// has never been successfully published. It is distinct from an absent/empty
// PublishedEtag (written by an older CLI that predates the field): the sentinel
// participates in diffing (desired is a real etag, so a publish is owed), while
// an empty value is excluded from planning so upgrading the CLI does not force a
// spurious republish.
const publishedEtagNever = "(not published)"

type DashboardState struct {
	resources.DashboardConfig
	// Published mirrors whether GetPublished succeeds. It is kept for backward
	// compatibility with older CLI versions reading this state, but it is NOT used
	// for planning: once a dashboard is published, GetPublished keeps returning the
	// previous revision even after the draft is updated, so Published cannot detect
	// stale published content. PublishedEtag is the signal used for planning.
	Published bool `json:"published"`

	// PublishedEtag records the draft etag that was in effect when the dashboard was
	// last successfully published. It is written by us (never read from remote: the
	// published API exposes no etag), and only assigned after a publish succeeds. When
	// it differs from the current draft etag, a publish is owed and the planner forces
	// an Update. See OverrideChangeDesc for the exact comparison.
	//
	// Limitation: this detects a publish that we failed to complete, not drift from an
	// out-of-band republish done in the UI (that would need a published-side revision id
	// the API does not expose).
	PublishedEtag string `json:"published_etag,omitempty"`
}

// We need these dummy methiods otherwise custom marshaller from DashboardConfig takes over and ignores Published field
func (s *DashboardState) UnmarshalJSON(b []byte) error {
	return marshal.Unmarshal(b, s)
}

func (s DashboardState) MarshalJSON() ([]byte, error) {
	return marshal.Marshal(s)
}

// ensureWorkspacePrefix adds the /Workspace prefix to the parent path if it's not already present.
// The backend removes this prefix from parent path, and thus it needs to be added back
// to match the local configuration. The default parent_path (i.e. ${workspace.resource_path})
// includes the /Workspace prefix, that's why we need to add it back here.
//
// If in the future `parent_path` from GET includes the /Workspace prefix, this logic
// will still be correct because creating "/Workspace/Workspace" is not allowed.
func ensureWorkspacePrefix(parentPath string) string {
	if parentPath == "/Workspace" || strings.HasPrefix(parentPath, "/Workspace/") {
		return parentPath
	}
	return path.Join("/Workspace", parentPath)
}

func (*ResourceDashboard) New(client *databricks.WorkspaceClient) *ResourceDashboard {
	return &ResourceDashboard{client: client}
}

func (*ResourceDashboard) PrepareState(input *resources.Dashboard) *DashboardState {
	return &DashboardState{
		DashboardConfig: input.DashboardConfig,
		Published:       true,
		// PublishedEtag is not a user-configurable field; it is written to state only
		// after a successful publish. OverrideChangeDesc ignores the desired (New) value
		// and compares the stored value against the current draft etag instead.
		PublishedEtag: "",
	}
}

func (r *ResourceDashboard) RemapState(state *DashboardState) *DashboardState {
	forceSendFields := utils.FilterFields[DashboardState](state.ForceSendFields, []string{
		"CreateTime",
		"DashboardId",
		"LifecycleState",
		"Path",
		"UpdateTime",
		"SerializedDashboard",
		"DatasetCatalog",
		"DatasetSchema",
	}...)

	// EmbedCredentials must always be included in ForceSendFields to ensure it's serialized
	// even when false (zero value).
	if !slices.Contains(forceSendFields, "EmbedCredentials") {
		forceSendFields = append(forceSendFields, "EmbedCredentials")
	}

	return &DashboardState{
		DashboardConfig: resources.DashboardConfig{
			DisplayName:         state.DisplayName,
			Etag:                state.Etag,
			ParentPath:          state.ParentPath,
			WarehouseId:         state.WarehouseId,
			SerializedDashboard: state.SerializedDashboard,
			EmbedCredentials:    state.EmbedCredentials,
			DatasetCatalog:      state.DatasetCatalog,
			DatasetSchema:       state.DatasetSchema,

			ForceSendFields: forceSendFields,

			// Output only fields. Remote changes to these are ignored via
			// ignore_remote_changes in resources.yml rather than zeroed here.
			CreateTime:     state.CreateTime,
			DashboardId:    state.DashboardId,
			LifecycleState: state.LifecycleState,
			Path:           state.Path,
			UpdateTime:     state.UpdateTime,
		},
		Published:     state.Published,
		PublishedEtag: state.PublishedEtag,
	}
}

func (r *ResourceDashboard) DoRead(ctx context.Context, id string) (*DashboardState, error) {
	var dashboard *dashboards.Dashboard
	var publishedDashboard *dashboards.PublishedDashboard
	var publishedErr error

	g, ctx := errgroup.WithContext(ctx)

	g.Go(func() error {
		var err error
		dashboard, err = r.client.Lakeview.Get(ctx, dashboards.GetDashboardRequest{
			DashboardId: id,
		})
		return err
	})

	g.Go(func() error {
		var err error
		publishedDashboard, err = r.client.Lakeview.GetPublished(ctx, dashboards.GetPublishedDashboardRequest{
			DashboardId: id,
		})
		// Store error but don't fail - dashboard might be unpublished
		publishedErr = err
		return nil
	})

	if err := g.Wait(); err != nil {
		return nil, err
	}

	// A trashed dashboard is considered deleted - return not found error
	if dashboard.LifecycleState == dashboards.LifecycleStateTrashed {
		return nil, apierr.ErrNotFound
	}

	// Determine if the dashboard is published
	published := publishedErr == nil

	// The published API exposes no etag, so we cannot know which draft revision is
	// actually published. As a best effort, report the current draft etag when the
	// dashboard is published (so a correctly-deployed dashboard shows no diff), and
	// the "never published" sentinel otherwise. OverrideChangeDesc does not trust this
	// value directly — it uses Published and Etag from this remote state — but it
	// still drives the diff entry that makes OverrideChangeDesc run.
	publishedEtag := publishedEtagNever
	if published {
		publishedEtag = dashboard.Etag
	}

	forceSendFields := utils.FilterFields[DashboardState](dashboard.ForceSendFields)
	// EmbedCredentials must always be included in ForceSendFields to ensure it's serialized
	// even when false (zero value).
	if !slices.Contains(forceSendFields, "EmbedCredentials") {
		forceSendFields = append(forceSendFields, "EmbedCredentials")
	}

	var embedCredentials bool
	if publishedDashboard != nil {
		embedCredentials = publishedDashboard.EmbedCredentials
	}

	return &DashboardState{
		DashboardConfig: resources.DashboardConfig{
			DisplayName:         dashboard.DisplayName,
			Etag:                dashboard.Etag,
			WarehouseId:         dashboard.WarehouseId,
			SerializedDashboard: dashboard.SerializedDashboard,
			ParentPath:          ensureWorkspacePrefix(dashboard.ParentPath),
			// diffs are detected via etags, which will change if dataset_catalog/dataset_schema is updated.
			DatasetCatalog: "",
			DatasetSchema:  "",

			// Output only fields.
			CreateTime:      dashboard.CreateTime,
			DashboardId:     dashboard.DashboardId,
			LifecycleState:  dashboard.LifecycleState,
			Path:            dashboard.Path,
			UpdateTime:      dashboard.UpdateTime,
			ForceSendFields: forceSendFields,

			EmbedCredentials: embedCredentials,
		},
		Published:     published,
		PublishedEtag: publishedEtag,
	}, nil
}

func prepareDashboardRequest(config *DashboardState) (dashboards.Dashboard, error) {
	dashboard := dashboards.Dashboard{
		DisplayName:         config.DisplayName,
		ParentPath:          config.ParentPath,
		WarehouseId:         config.WarehouseId,
		Etag:                config.Etag,
		CreateTime:          "",
		DashboardId:         "",
		LifecycleState:      "",
		Path:                "",
		SerializedDashboard: "",
		UpdateTime:          "",
		// Fields like "embed_credentials" are part of the bundle configuration but not the create request here.
		// Thus we need to filter such fields out.
		ForceSendFields: utils.FilterFields[dashboards.Dashboard](config.ForceSendFields),
	}
	v := config.SerializedDashboard
	if serializedDashboard, ok := v.(string); ok {
		// If serialized dashboard is already a string, we can use it directly.
		dashboard.SerializedDashboard = serializedDashboard
	} else if v != nil {
		// If it's inlined in the bundle config as a map, we need to marshal it to a string.
		b, err := json.Marshal(v)
		if err != nil {
			return dashboards.Dashboard{}, fmt.Errorf("failed to marshal serialized dashboard: %w", err)
		}
		dashboard.SerializedDashboard = string(b)
	}
	return dashboard, nil
}

func (r *ResourceDashboard) publishDashboard(ctx context.Context, id string, config *DashboardState) (*dashboards.PublishedDashboard, error) {
	// embed_credentials as a zero valued default in resourcemutator/resource_mutator.go.
	// Thus we always need to include it in the ForceSendFields list to ensure that it is sent to the server.
	forceSendFields := utils.FilterFields[dashboards.PublishRequest](config.ForceSendFields)
	if !slices.Contains(forceSendFields, "EmbedCredentials") {
		forceSendFields = append(forceSendFields, "EmbedCredentials")
	}

	return r.client.Lakeview.Publish(ctx, dashboards.PublishRequest{
		DashboardId:      id,
		EmbedCredentials: config.EmbedCredentials,
		WarehouseId:      config.WarehouseId,
		ForceSendFields:  forceSendFields,
	})
}

func responseToState(createOrUpdateResp *dashboards.Dashboard, publishResp *dashboards.PublishedDashboard, serializedDashboard string, published bool, publishedEtag string) *DashboardState {
	forceSendFields := utils.FilterFields[DashboardState](createOrUpdateResp.ForceSendFields)
	// EmbedCredentials must always be included in ForceSendFields to ensure it's serialized
	// even when false (zero value).
	if !slices.Contains(forceSendFields, "EmbedCredentials") {
		forceSendFields = append(forceSendFields, "EmbedCredentials")
	}

	var embedCredentials bool
	if publishResp != nil {
		embedCredentials = publishResp.EmbedCredentials
	}

	return &DashboardState{
		DashboardConfig: resources.DashboardConfig{
			DisplayName:         createOrUpdateResp.DisplayName,
			Etag:                createOrUpdateResp.Etag,
			WarehouseId:         createOrUpdateResp.WarehouseId,
			SerializedDashboard: serializedDashboard,
			ParentPath:          ensureWorkspacePrefix(createOrUpdateResp.ParentPath),
			DatasetCatalog:      "",
			DatasetSchema:       "",

			// Output only fields
			CreateTime:      createOrUpdateResp.CreateTime,
			DashboardId:     createOrUpdateResp.DashboardId,
			LifecycleState:  createOrUpdateResp.LifecycleState,
			Path:            createOrUpdateResp.Path,
			UpdateTime:      createOrUpdateResp.UpdateTime,
			ForceSendFields: forceSendFields,

			EmbedCredentials: embedCredentials,
		},
		Published:     published,
		PublishedEtag: publishedEtag,
	}
}

func (r *ResourceDashboard) DoCreate(ctx context.Context, engine *StateSaver, config *DashboardState) (string, *DashboardState, error) {
	dashboard, err := prepareDashboardRequest(config)
	if err != nil {
		return "", nil, err
	}

	createResp, err := r.client.Lakeview.Create(ctx, dashboards.CreateDashboardRequest{
		Dashboard:      dashboard,
		DatasetCatalog: config.DatasetCatalog,
		DatasetSchema:  config.DatasetSchema,

		ForceSendFields: nil,
	})

	// The API returns 404 if the parent directory doesn't exist.
	// If the parent directory doesn't exist, create it and try again.
	if err != nil && apierr.IsMissing(err) {
		err = r.client.Workspace.MkdirsByPath(ctx, config.ParentPath)
		if err != nil {
			return "", nil, fmt.Errorf("failed to create parent directory: %w", err)
		}
		createResp, err = r.client.Lakeview.Create(ctx, dashboards.CreateDashboardRequest{
			Dashboard:      dashboard,
			DatasetCatalog: config.DatasetCatalog,
			DatasetSchema:  config.DatasetSchema,

			ForceSendFields: nil,
		})
	}
	if err != nil {
		return "", nil, err
	}

	// Persist the etag in state.
	config.Etag = createResp.Etag
	// Save before publishing with PublishedEtag=(not published) and Published=false:
	// the draft exists but publish has not happened yet. If publish is interrupted, the
	// next plan sees PublishedEtag != etag (sentinel vs the draft etag) and re-publishes
	// on a plain deploy. Published=false is kept only for backward compatibility.
	config.PublishedEtag = publishedEtagNever
	SaveStateWith(ctx, engine, createResp.DashboardId, config, &config.Published, false)

	var publishResp *dashboards.PublishedDashboard
	// Note, today config.Published is always true (we do not have this field in input config).
	if config.Published {
		publishResp, err = r.publishDashboard(ctx, createResp.DashboardId, config)
		if err != nil {
			return "", nil, err
		}
	}

	// Publish succeeded: record the draft etag we published so the next plan sees no diff.
	config.PublishedEtag = createResp.Etag

	return createResp.DashboardId, responseToState(createResp, publishResp, dashboard.SerializedDashboard, config.Published, config.PublishedEtag), nil
}

func (r *ResourceDashboard) DoUpdate(ctx context.Context, engine *StateSaver, id string, config *DashboardState, _ *PlanEntry) (*DashboardState, error) {
	dashboard, err := prepareDashboardRequest(config)
	if err != nil {
		return nil, err
	}

	// TODO: if the only thing that changed was "published", we can skip Update()?

	updateResp, err := r.client.Lakeview.Update(ctx, dashboards.UpdateDashboardRequest{
		DashboardId:    id,
		Dashboard:      dashboard,
		DatasetCatalog: config.DatasetCatalog,
		DatasetSchema:  config.DatasetSchema,

		ForceSendFields: nil,
	})
	if err != nil {
		return nil, err
	}

	// Persist the new draft etag before publishing, and mark the publish as owed
	// (PublishedEtag=(not published)): the PATCH bumped the draft etag, so the
	// previously-published content is now stale. If publish fails, the next plan sees
	// PublishedEtag != etag and re-publishes on a plain deploy (no --force needed).
	// PublishedEtag, not the draft etag, is what makes this recoverable: the draft etag
	// in state matches remote, so CheckDashboardsModifiedRemotely does not fire.
	config.Etag = updateResp.Etag
	config.PublishedEtag = publishedEtagNever
	engine.SaveState(ctx, id, config)

	var publishResp *dashboards.PublishedDashboard
	// Note, today config.Published is always true (we do not have this field in input config).
	if config.Published {
		publishResp, err = r.publishDashboard(ctx, id, config)
		if err != nil {
			return nil, err
		}
	}

	// Publish succeeded: record the draft etag we published.
	config.PublishedEtag = updateResp.Etag

	return responseToState(updateResp, publishResp, dashboard.SerializedDashboard, config.Published, config.PublishedEtag), nil
}

func (r *ResourceDashboard) DoDelete(ctx context.Context, id string, _ *DashboardState) error {
	return r.client.Lakeview.Trash(ctx, dashboards.TrashDashboardRequest{
		DashboardId: id,
	})
}

func (r *ResourceDashboard) OverrideChangeDesc(_ context.Context, path *structpath.PathNode, change *ChangeDesc, remoteState *DashboardState) error {
	switch path.String() {
	case "etag":
		// change.New is always nil for etag because it's not present in the config
		// We compare stored etag with remote one.
		if change.Old == change.Remote {
			change.Action = deployplan.Skip
		} else {
			change.Action = deployplan.Update
		}
	case "published_etag":
		// published_etag is written by us and never present in config, so change.New
		// is always empty. It records the draft etag that was last successfully
		// published; a publish is owed whenever it does not match the current draft.
		//
		// An empty stored value means the state was written by an older CLI that
		// predates this field: exclude it from planning (fall back to Published) so
		// upgrading does not force a spurious republish.
		stored, _ := change.Old.(string)
		switch {
		case stored == "":
			change.Action = deployplan.Skip
			change.Reason = deployplan.ReasonMissingInRemote
		case remoteState != nil && remoteState.Published && stored == remoteState.Etag:
			// The published content matches the current draft: nothing to do.
			change.Action = deployplan.Skip
		default:
			// Never published, or the draft advanced past what we published: publish owed.
			change.Action = deployplan.Update
		}
	}

	return nil
}
