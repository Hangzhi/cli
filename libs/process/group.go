package process

import "time"

// processGroupGracePeriod bounds how long WithProcessGroup waits after the
// context is cancelled before escalating to SIGKILL. It mirrors the 10s grace
// period used elsewhere for subprocess termination (see experimental/ssh).
const processGroupGracePeriod = 10 * time.Second
