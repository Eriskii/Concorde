// Live CPU<->GPU visibility probes. A prelude (`live.rs`, one per variant) defines:
//   V        the variant's number (kernel names end in _V)
//   BUFQ     the address-space qualifier of the shared words (`device`, `coherent(device) device`, `volatile device`)
//   WORD     their type (`atomic_uint` or `uint`)
//   LOAD(p)  STORE(p, v)  FENCE()   how a word is read and written, and the fence around it (or nothing)
//
// Every loop is bounded by a fuel the host sets (`budget.rs`); a kernel that runs out writes its status and returns.

#define CAT2(a, b) a##_##b
#define CAT(a, b) CAT2(a, b)

struct PingParams {
    uint fuel; // poll steps at most
    uint cap;  // log entries at most
};

// Log words of `mk_ping`.
#define LOG_POLLS 0   // poll steps taken
#define LOG_LAST 1    // the last value seen
#define LOG_STATUS 2  // 1: told to stop; 2: out of fuel
#define LOG_N 3       // entries logged
#define LOG_AT 4      // entry j: LOG_AT + 2j the poll step (from 1), LOG_AT + 2j + 1 the value

#define START_MARK 0x80000000u
#define STOP 0xFFFFFFFFu

// One thread, one lease: announces itself in `outbox` (START_MARK), then polls `inbox`, which the CPU keeps
// rewriting with rising values; logs the poll step of every new value it sees and echoes the value in `outbox`.
// Ends on its fuel, or when it sees STOP.
kernel void CAT(mk_ping, V)(BUFQ WORD* inbox [[buffer(0)]], BUFQ WORD* outbox [[buffer(1)]],
                            device uint* log [[buffer(2)]], constant PingParams& p [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid != 0) {
        return;
    }
    STORE(outbox, START_MARK);
    FENCE();
    uint seen = 0, n = 0, i = 0, status = 2;
    for (; i < p.fuel; i++) {
        FENCE();
        uint v = LOAD(inbox);
        if (v != seen) {
            seen = v;
            if (v == STOP) {
                status = 1;
                i++;
                break;
            }
            STORE(outbox, v);
            FENCE();
            if (n < p.cap) {
                log[LOG_AT + 2 * n] = i + 1;
                log[LOG_AT + 2 * n + 1] = v;
                n++;
            }
        }
    }
    log[LOG_POLLS] = i;
    log[LOG_LAST] = seen;
    log[LOG_N] = n;
    log[LOG_STATUS] = status;
}

struct CountParams {
    uint steps; // values published: 1..=steps
    uint burn;  // dependent FMAs between two values (at most 32)
};

// One thread publishes 1, 2, ..., steps in `outbox`, `burn` dependent FMAs apart: does the CPU see the values rise
// while the kernel runs, and how late?
kernel void CAT(mk_count, V)(BUFQ WORD* outbox [[buffer(0)]], device uint* log [[buffer(1)]],
                             constant CountParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0) {
        return;
    }
    float x = 1.0f, y = 0.5f;
    uint burn = min(p.burn, 32u);
    for (uint i = 1; i <= p.steps; i++) {
        for (uint k = 0; k < burn; k++) {
            x = fma(x, 1.0000001f, y);
        }
        STORE(outbox, i);
        FENCE();
    }
    log[0] = p.steps;
    log[1] = as_type<uint>(x);
}
