//go:build unix

package process

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"syscall"
)

// WithProcessGroup makes the child the leader of a new process group and, when
// the context is cancelled, signals the entire group rather than just the child.
//
// exec.CommandContext's default cancellation only SIGKILLs the direct child, so
// a tool that fans out to its own subprocesses (e.g. `uv sync` spawning Python
// and build backends) leaves those grandchildren running as orphans when the CLI
// receives SIGINT/SIGTERM. Putting the child in its own group and signalling the
// group (negative PID) delivers SIGTERM to every descendant at once, giving them
// a chance to exit cleanly; WaitDelay then escalates to SIGKILL if the leader
// hangs past the grace period.
func WithProcessGroup() execOption {
	return func(_ context.Context, c *exec.Cmd) error {
		if c.SysProcAttr == nil {
			c.SysProcAttr = &syscall.SysProcAttr{}
		}
		c.SysProcAttr.Setpgid = true

		c.WaitDelay = processGroupGracePeriod
		c.Cancel = func() error {
			// With Setpgid and Pgid unset, the child's group ID equals its PID;
			// a negative PID targets the whole group. Map "no such process" to
			// os.ErrProcessDone so a benign exit/cancel race is not surfaced as a
			// Wait error.
			err := syscall.Kill(-c.Process.Pid, syscall.SIGTERM)
			if errors.Is(err, syscall.ESRCH) {
				return os.ErrProcessDone
			}
			return err
		}
		return nil
	}
}
