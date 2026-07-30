//go:build unix

package process

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestWithProcessGroupReapsGrandchild verifies that cancelling the context kills
// the whole process group, not just the direct child. The shell (the group
// leader) backgrounds a long sleep — a grandchild of the test process — and
// records its PID; after cancellation that grandchild must be gone.
func TestWithProcessGroupReapsGrandchild(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())

	pidFile := filepath.Join(t.TempDir(), "grandchild.pid")
	// $1 is pidFile: background a sleep, record its PID, then wait on it so the
	// shell stays alive as the group leader until the group is signalled.
	script := []string{"sh", "-c", `sleep 300 & echo $! > "$1"; wait`, "sh", pidFile}

	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = Background(ctx, script, WithProcessGroup())
	}()

	grandchildPid := waitForPid(t, pidFile)

	cancel()

	select {
	case <-done:
	case <-time.After(processGroupGracePeriod + 5*time.Second):
		t.Fatal("Background did not return after context cancellation")
	}

	// The grandchild inherited the leader's group, so the group SIGTERM reaches
	// it directly. Poll briefly to let the kernel deliver the signal and reap it.
	assert.Eventually(t, func() bool {
		return errIsProcessGone(syscall.Kill(grandchildPid, 0))
	}, 5*time.Second, 20*time.Millisecond, "grandchild %d was orphaned, not reaped", grandchildPid)
}

// waitForPid waits for the shell to write the grandchild PID and returns it.
func waitForPid(t *testing.T, pidFile string) int {
	t.Helper()
	var pid int
	require.Eventually(t, func() bool {
		b, err := os.ReadFile(pidFile)
		if err != nil {
			return false
		}
		pid, err = strconv.Atoi(strings.TrimSpace(string(b)))
		return err == nil && pid > 0
	}, 5*time.Second, 20*time.Millisecond, "grandchild PID was never recorded")
	return pid
}

// errIsProcessGone reports whether a signal-0 probe means the process no longer
// exists (ESRCH). A dead-but-unreaped zombie would answer differently, but the
// grandchild reparents to init on the leader's death and is reaped there.
func errIsProcessGone(err error) bool {
	return errors.Is(err, syscall.ESRCH)
}
