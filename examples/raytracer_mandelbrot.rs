// Real-world standard Rust floating-point gauntlet:
//   1. 3D Vec3 ray-sphere intersection tracer (`struct Vec3`, `impl`, `.sqrt()`, `Option<f64>`)
//   2. Mandelbrot set escape-time fractal over 40x24 grid
//   3. 4-body gravitational N-body symplectic integrator (`&mut [Body]`, `.abs()`, `+=`/`-=` on `f64`)
//   4. IEEE-754 bit-exact `to_bits`/`from_bits`, `NaN` comparisons, `as` casts, and `&str` printing.

const PI: f64 = 3.141592653589793;
const NEG_EPS: f64 = -1e-9;

struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    fn new(x: f64, y: f64, z: f64) -> Vec3 {
        Vec3 { x, y, z }
    }

    fn add(&self, o: &Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    fn sub(&self, o: &Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    fn scale(&self, s: f64) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }

    fn dot(&self, o: &Vec3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    fn cross(&self, o: &Vec3) -> Vec3 {
        Vec3::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }

    fn len(&self) -> f64 {
        self.dot(self).sqrt()
    }

    fn norm(&self) -> Vec3 {
        let l = self.len();
        self.scale(1.0 / l)
    }
}

struct Sphere {
    center: Vec3,
    radius: f64,
}

fn intersect_sphere(ro: &Vec3, rd: &Vec3, sp: &Sphere) -> Option<f64> {
    let oc = ro.sub(&sp.center);
    let b = oc.dot(rd);
    let c = oc.dot(&oc) - sp.radius * sp.radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t > 0.001 { Some(t) } else { None }
}

fn run_raytracer() -> (i64, u64) {
    let spheres = [
        Sphere { center: Vec3::new(0.0, 0.0, -4.0), radius: 1.2 },
        Sphere { center: Vec3::new(-1.8, 0.4, -5.0), radius: 0.9 },
        Sphere { center: Vec3::new(1.7, -0.3, -4.5), radius: 0.85 },
    ];
    let cam = Vec3::new(0.0, 0.0, 0.0);
    let light = Vec3::new(2.0, 3.0, 1.0).norm();
    let mut hits: i64 = 0;
    let mut light_sum: f64 = 0.0;

    let mut py: i64 = 0;
    while py < 24 {
        let v = (12.0 - (py as f64)) / 12.0;
        let mut px: i64 = 0;
        while px < 32 {
            let u = ((px as f64) - 16.0) / 16.0;
            let rd = Vec3::new(u, v, -1.5).norm();
            let mut best_t: f64 = 1e9;
            let mut hit_idx: i64 = -1;
            let mut si: usize = 0;
            while si < 3 {
                if let Some(t) = intersect_sphere(&cam, &rd, &spheres[si]) {
                    if t < best_t {
                        best_t = t;
                        hit_idx = si as i64;
                    }
                }
                si += 1;
            }
            if hit_idx >= 0 {
                hits += 1;
                let hp = cam.add(&rd.scale(best_t));
                let n = hp.sub(&spheres[hit_idx as usize].center).norm();
                let diff = n.dot(&light);
                if diff > 0.0 {
                    light_sum += diff;
                }
            }
            px += 1;
        }
        py += 1;
    }
    (hits, light_sum.to_bits())
}

fn run_mandelbrot() -> i64 {
    let mut total_iters: i64 = 0;
    let mut py: i64 = 0;
    while py < 24 {
        let ci = -1.2 + (py as f64) * 0.1;
        let mut px: i64 = 0;
        while px < 40 {
            let cr = -2.0 + (px as f64) * 0.075;
            let mut zr: f64 = 0.0;
            let mut zi: f64 = 0.0;
            let mut it: i64 = 0;
            while it < 64 {
                let zr2 = zr * zr;
                let zi2 = zi * zi;
                if zr2 + zi2 > 4.0 {
                    break;
                }
                zi = 2.0 * zr * zi + ci;
                zr = zr2 - zi2 + cr;
                it += 1;
            }
            total_iters += it;
            px += 1;
        }
        py += 1;
    }
    total_iters
}

struct Body {
    x: f64,
    y: f64,
    vx: f64,
    vy: f64,
    mass: f64,
}

fn step_nbody(bodies: &mut [Body], dt: f64) {
    let n = bodies.len();
    let mut i: usize = 0;
    while i < n {
        let mut j: usize = i + 1;
        while j < n {
            let dx = bodies[j].x - bodies[i].x;
            let dy = bodies[j].y - bodies[i].y;
            let dist2 = dx * dx + dy * dy + 0.01;
            let inv_d3 = dt / (dist2 * dist2.sqrt());
            let mi = bodies[i].mass;
            let mj = bodies[j].mass;
            bodies[i].vx += dx * mj * inv_d3;
            bodies[i].vy += dy * mj * inv_d3;
            bodies[j].vx -= dx * mi * inv_d3;
            bodies[j].vy -= dy * mi * inv_d3;
            j += 1;
        }
        i += 1;
    }
    let mut k: usize = 0;
    while k < n {
        let vx = bodies[k].vx;
        let vy = bodies[k].vy;
        bodies[k].x += vx * dt;
        bodies[k].y += vy * dt;
        k += 1;
    }
}

fn nbody_energy(bodies: &[Body]) -> f64 {
    let n = bodies.len();
    let mut e: f64 = 0.0;
    let mut i: usize = 0;
    while i < n {
        let v2 = bodies[i].vx * bodies[i].vx + bodies[i].vy * bodies[i].vy;
        e += 0.5 * bodies[i].mass * v2;
        let mut j: usize = i + 1;
        while j < n {
            let dx = bodies[j].x - bodies[i].x;
            let dy = bodies[j].y - bodies[i].y;
            let r = (dx * dx + dy * dy + 0.01).sqrt();
            e -= (bodies[i].mass * bodies[j].mass) / r;
            j += 1;
        }
        i += 1;
    }
    e
}

fn main() {
    let (hits, light_bits) = run_raytracer();
    let mandel = run_mandelbrot();

    let mut bodies = [
        Body { x: 0.0, y: 0.0, vx: 0.0, vy: 0.0, mass: 10.0 },
        Body { x: 2.0, y: 0.0, vx: 0.0, vy: 2.1, mass: 0.5 },
        Body { x: -3.0, y: 0.5, vx: 0.1, vy: -1.7, mass: 0.8 },
        Body { x: 0.0, y: 4.0, vx: -1.5, vy: 0.0, mass: 0.3 },
    ];
    let e0 = nbody_energy(&bodies);
    let mut s: i64 = 0;
    while s < 50 {
        step_nbody(&mut bodies, 0.01);
        s += 1;
    }
    let e1 = nbody_energy(&bodies);
    let drift_ok = (e1 - e0).abs() < 0.1;

    // Cross product orthogonality + IEEE-754 to_bits/from_bits + NaN semantics
    let a = Vec3::new(1.0, 2.0, 3.0);
    let b = Vec3::new(-4.0, 5.0, -6.0);
    let c = a.cross(&b);
    let ortho = c.dot(&a).abs() < 1e-12;

    let neg_pi = f64::from_bits(PI.to_bits() ^ (1u64 << 63));
    let nan = 0.0 / 0.0;
    let mut nan_mask: i64 = 0;
    if nan == nan {
        nan_mask += 1;
    }
    if nan != nan {
        nan_mask += 2;
    }
    if nan < 1.0 {
        nan_mask += 4;
    }
    if nan <= 1.0 {
        nan_mask += 8;
    }
    if nan > 1.0 {
        nan_mask += 16;
    }
    if nan >= 1.0 {
        nan_mask += 32;
    }

    let tag: &str = "fp_ok";
    println!(
        "{} hits={} light={} mandel={} e1={} drift={} ortho={} neg_pi={} eps={} nan={}",
        tag,
        hits,
        light_bits,
        mandel,
        e1.to_bits(),
        drift_ok as i64,
        ortho as i64,
        (neg_pi * 1000.0) as i64,
        (NEG_EPS * 1e9) as i64,
        nan_mask,
    );
}
