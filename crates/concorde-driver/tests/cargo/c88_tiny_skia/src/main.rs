use tiny_skia::{Color, FillRule, Paint, PathBuilder, Pixmap, Stroke, Transform};

fn main() {
    let mut pixmap = Pixmap::new(64, 64).expect("pixmap");
    pixmap.fill(Color::from_rgba8(16, 24, 32, 255));

    let mut pb = PathBuilder::new();
    pb.move_to(8.0, 8.0);
    pb.line_to(56.0, 12.0);
    pb.line_to(48.0, 56.0);
    pb.line_to(12.0, 48.0);
    pb.close();
    let path = pb.finish().expect("path");

    let mut paint = Paint::default();
    paint.set_color_rgba8(220, 90, 40, 200);
    paint.anti_alias = true;
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    let mut stroke_paint = Paint::default();
    stroke_paint.set_color_rgba8(40, 200, 255, 255);
    stroke_paint.anti_alias = true;
    let stroke = Stroke { width: 2.5, ..Stroke::default() };
    pixmap.stroke_path(&path, &stroke_paint, &stroke, Transform::identity(), None);

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut non_bg = 0usize;
    for px in pixmap.pixels() {
        let v = px.red() as u64 | ((px.green() as u64) << 8) | ((px.blue() as u64) << 16) | ((px.alpha() as u64) << 24);
        if (px.red(), px.green(), px.blue()) != (16, 24, 32) {
            non_bg += 1;
        }
        hash = (hash ^ v).wrapping_mul(0x100_0000_01b3);
    }
    println!("tiny_skia pixels={} non_bg={non_bg} hash={hash:#018x}", pixmap.pixels().len());
}
