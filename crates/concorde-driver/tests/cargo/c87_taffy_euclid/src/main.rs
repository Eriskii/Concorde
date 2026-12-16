use euclid::{Point2D, Size2D, Transform2D, UnknownUnit};
use taffy::prelude::*;

fn main() {
    let mut tree: TaffyTree<()> = TaffyTree::new();
    let child_a = tree
        .new_leaf(Style {
            size: Size { width: length(120.0), height: length(40.0) },
            margin: taffy::Rect { left: length(8.0), right: length(8.0), top: length(4.0), bottom: length(4.0) },
            ..Default::default()
        })
        .unwrap();
    let child_b = tree
        .new_leaf(Style {
            flex_grow: 1.0,
            size: Size { width: auto(), height: length(40.0) },
            ..Default::default()
        })
        .unwrap();
    let root = tree
        .new_with_children(
            Style {
                display: Display::Flex,
                flex_direction: FlexDirection::Row,
                align_items: Some(AlignItems::CENTER),
                size: Size { width: length(400.0), height: length(100.0) },
                padding: taffy::Rect { left: length(10.0), right: length(10.0), top: length(10.0), bottom: length(10.0) },
                ..Default::default()
            },
            &[child_a, child_b],
        )
        .unwrap();
    tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    let la = tree.layout(child_a).unwrap();
    let lb = tree.layout(child_b).unwrap();
    println!(
        "taffy a=({:.1},{:.1},{:.1}x{:.1}) b=({:.1},{:.1},{:.1}x{:.1})",
        la.location.x, la.location.y, la.size.width, la.size.height, lb.location.x, lb.location.y, lb.size.width, lb.size.height
    );

    let r1: euclid::Rect<f32, UnknownUnit> = euclid::Rect::new(Point2D::new(10.0, 20.0), Size2D::new(100.0, 50.0));
    let r2: euclid::Rect<f32, UnknownUnit> = euclid::Rect::new(Point2D::new(60.0, 30.0), Size2D::new(80.0, 60.0));
    let inter = r1.intersection(&r2).unwrap();
    let xf: Transform2D<f32, UnknownUnit, UnknownUnit> = Transform2D::scale(2.0, 3.0).then_translate(euclid::vec2(5.0, -4.0));
    let pt = xf.transform_point(inter.origin);
    println!("euclid inter_area={:.1} pt=({:.1},{:.1})", inter.area(), pt.x, pt.y);
}
