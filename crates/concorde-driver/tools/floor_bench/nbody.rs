// Release-build benchmark (docs/FLOOR.md): the n-body simulation (f64 arithmetic in tight loops).
const PI: f64 = 3.141592653589793;
const SOLAR_MASS: f64 = 4.0 * PI * PI;
const DAYS_PER_YEAR: f64 = 365.24;

#[derive(Clone, Copy)]
struct Body {
    p: [f64; 3],
    v: [f64; 3],
    m: f64,
}

fn energy(b: &[Body]) -> f64 {
    let mut e = 0.0;
    for i in 0..b.len() {
        let s = b[i].v[0] * b[i].v[0] + b[i].v[1] * b[i].v[1] + b[i].v[2] * b[i].v[2];
        e += 0.5 * b[i].m * s;
        for j in i + 1..b.len() {
            let d = [b[i].p[0] - b[j].p[0], b[i].p[1] - b[j].p[1], b[i].p[2] - b[j].p[2]];
            e -= b[i].m * b[j].m / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        }
    }
    e
}

fn advance(b: &mut [Body], dt: f64) {
    let n = b.len();
    for i in 0..n {
        for j in i + 1..n {
            let d = [b[i].p[0] - b[j].p[0], b[i].p[1] - b[j].p[1], b[i].p[2] - b[j].p[2]];
            let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let mag = dt / (d2 * d2.sqrt());
            let (mi, mj) = (b[i].m, b[j].m);
            for k in 0..3 {
                b[i].v[k] -= d[k] * mj * mag;
                b[j].v[k] += d[k] * mi * mag;
            }
        }
    }
    for x in b.iter_mut() {
        for k in 0..3 {
            x.p[k] += dt * x.v[k];
        }
    }
}

fn main() {
    let mut b = [
        Body { p: [0.0; 3], v: [0.0; 3], m: SOLAR_MASS },
        Body {
            p: [4.84143144246472090e+00, -1.16032004402742839e+00, -1.03622044471123109e-01],
            v: [
                1.66007664274403694e-03 * DAYS_PER_YEAR,
                7.69901118419740425e-03 * DAYS_PER_YEAR,
                -6.90460016972063023e-05 * DAYS_PER_YEAR,
            ],
            m: 9.54791938424326609e-04 * SOLAR_MASS,
        },
        Body {
            p: [8.34336671824457987e+00, 4.12479856412430479e+00, -4.03523417114321381e-01],
            v: [
                -2.76742510726862411e-03 * DAYS_PER_YEAR,
                4.99852801234917238e-03 * DAYS_PER_YEAR,
                2.30417297573763929e-05 * DAYS_PER_YEAR,
            ],
            m: 2.85885980666130812e-04 * SOLAR_MASS,
        },
        Body {
            p: [1.28943695621391310e+01, -1.51111514016986312e+01, -2.23307578892655734e-01],
            v: [
                2.96460137564761618e-03 * DAYS_PER_YEAR,
                2.37847173959480950e-03 * DAYS_PER_YEAR,
                -2.96589568540237556e-05 * DAYS_PER_YEAR,
            ],
            m: 4.36624404335156298e-05 * SOLAR_MASS,
        },
        Body {
            p: [1.53796971148509165e+01, -2.59193146099879641e+01, 1.79258772950371181e-01],
            v: [
                2.68067772490389322e-03 * DAYS_PER_YEAR,
                1.62824170038242295e-03 * DAYS_PER_YEAR,
                -9.51592254519715870e-05 * DAYS_PER_YEAR,
            ],
            m: 5.15138902046611451e-05 * SOLAR_MASS,
        },
    ];
    let mut p = [0.0; 3];
    for x in &b {
        for k in 0..3 {
            p[k] += x.v[k] * x.m;
        }
    }
    for k in 0..3 {
        b[0].v[k] = -p[k] / SOLAR_MASS;
    }
    println!("{:.9}", energy(&b));
    for _ in 0..1_000_000 {
        advance(&mut b, 0.01);
    }
    println!("{:.9}", energy(&b));
}
