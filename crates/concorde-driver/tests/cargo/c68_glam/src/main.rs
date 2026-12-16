use glam::{Affine3A, DVec3, Mat4, Quat, Vec2, Vec3, Vec3A, Vec4};

fn main() {
    let a = Vec3::new(1.0, 2.0, 3.0);
    let b = Vec3::new(-4.0, 5.0, -6.0);
    let c = a.cross(b);
    let d = a.dot(b);
    println!("vec3 dot={d:.4} cross=({:.4},{:.4},{:.4}) len={:.4}", c.x, c.y, c.z, c.length());

    let q1 = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    let q2 = Quat::from_rotation_x(std::f32::consts::FRAC_PI_4);
    let q = (q1 * q2).normalize();
    let v = q * Vec3::X;
    let qs = q1.slerp(q2, 0.35);
    println!("quat rot=({:.4},{:.4},{:.4}) slerp=({:.4},{:.4},{:.4},{:.4})", v.x, v.y, v.z, qs.x, qs.y, qs.z, qs.w);

    let m = Mat4::from_scale_rotation_translation(Vec3::new(2.0, 3.0, 0.5), q, Vec3::new(10.0, -5.0, 2.5));
    let inv = m.inverse();
    let p = Vec3::new(3.0, -2.0, 4.0);
    let tp = m.transform_point3(p);
    let back = inv.transform_point3(tp);
    println!("mat4 det={:.4} err={:.6}", m.determinant(), (back - p).length());

    let aff = Affine3A::from_scale_rotation_translation(Vec3::splat(1.5), q1, Vec3::new(1.0, 2.0, 3.0));
    let va = aff.transform_point3a(Vec3A::new(4.0, 5.0, 6.0));
    println!("affine3a=({:.4},{:.4},{:.4})", va.x, va.y, va.z);

    let v2 = Vec2::new(3.0, 4.0).perp();
    let v4 = Vec4::new(1.0, 2.0, 3.0, 4.0).lerp(Vec4::splat(10.0), 0.25);
    let dv = DVec3::new(1.25, -2.5, 3.75).normalize();
    println!("v2=({:.2},{:.2}) v4=({:.2},{:.2},{:.2},{:.2}) dv=({:.6},{:.6},{:.6})", v2.x, v2.y, v4.x, v4.y, v4.z, v4.w, dv.x, dv.y, dv.z);
}
