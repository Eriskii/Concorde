#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

// Point location on the ray-tracing units (concorde-silicon `gpu::rt`): every interval lo..hi of byte offsets at
// nesting depth d is a rectangle of triangles in the plane z = ZTOP - d, over x = offset mod 2^22 and y = offset /
// 2^22 (an interval that crosses a row is one rectangle per row). A query offset is a ray from (x + 0.5, y + 0.5, -1)
// along +z: its closest hit is the deepest interval that contains the offset. The traversal is the hardware's; the
// kernel has no loop.

struct RtP { uint n; uint any; };

kernel void sil_rt_stab(primitive_acceleration_structure accel [[buffer(0)]],
                        device const uint* q [[buffer(1)]], device const uint* prim_node [[buffer(2)]],
                        device uint* out [[buffer(3)]], constant RtP& p [[buffer(4)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= p.n) {
        return;
    }
    uint x = q[tid];
    ray r;
    r.origin = float3(float(x & 0x3FFFFFu) + 0.5f, float(x >> 22) + 0.5f, -1.0f);
    r.direction = float3(0.0f, 0.0f, 1.0f);
    r.min_distance = 0.0f;
    r.max_distance = 1.0e9f;
    intersector<> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    // Any hit is the answer when no two intervals overlap (sorted keys): the traversal may stop at the first.
    isect.accept_any_intersection(p.any != 0u);
    intersection_result<> res = isect.intersect(r, accel);
    out[tid] = res.type == intersection_type::triangle ? prim_node[res.primitive_id] : 0xFFFFFFFFu;
}

struct BsP { uint n; uint n_nodes; uint climb; };

// The same answer by the GPU's own loads: the last interval (pre-order, so sorted by `lo`) whose `lo` is at most the
// offset, by binary search (at most 32 steps), then up its parents (at most `climb` steps, the measured maximum
// depth plus one) to the first that contains it. `0xFFFFFFFE` if the climb ran out (a status, never expected).
kernel void sil_bs_stab(device const uint* lo [[buffer(0)]], device const uint* hi [[buffer(1)]],
                        device const uint* parent [[buffer(2)]], device const uint* q [[buffer(3)]],
                        device uint* out [[buffer(4)]], constant BsP& p [[buffer(5)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= p.n) {
        return;
    }
    uint x = q[tid];
    uint a = 0, b = p.n_nodes;
    for (uint k = 0; k < 32u && a + 1u < b; k++) {
        uint m = (a + b) >> 1;
        if (lo[m] <= x) {
            a = m;
        } else {
            b = m;
        }
    }
    uint res = 0xFFFFFFFEu;
    uint v = (p.n_nodes > 0u && lo[a] <= x) ? a : 0xFFFFFFFFu;
    for (uint k = 0; k < p.climb; k++) {
        if (v == 0xFFFFFFFFu) {
            res = 0xFFFFFFFFu;
            break;
        }
        if (x < hi[v]) {
            res = v;
            break;
        }
        v = parent[v];
    }
    out[tid] = res;
}
