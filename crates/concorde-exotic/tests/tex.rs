//! The streaming folds (`shaders/tex.metal`) from a buffer, plain and compressed textures (blit- and kernel-filled) and
//! a u8 column, against `tex::fold_twin`. Run serially with `CONCORDE_GPU_MAX_MS=100`.

use concorde_exotic::tex::{Tex, fold_twin};
use concorde_hw::util::Rng;

#[test]
fn folds_equal_twin() {
    let (w, h, k) = (256usize, 128usize, 16usize);
    let mut rng = Rng(4);
    let data: Vec<u32> = (0..w * h).map(|_| rng.below(200) as u32).collect();
    let want = fold_twin(&data, w, h, k);
    let tex = Tex::new().expect("GPU");
    let buf = tex.upload(&data).expect("upload");
    assert_eq!(tex.read(Some(&buf), None, w, h, k).expect("buffer").1, want, "buffer");
    for (optimized, write) in [(false, false), (true, false), (true, true)] {
        let t = tex.texture(w, h, optimized, write).expect("texture");
        if write {
            tex.fill_kernel(&buf, &t, w, h).expect("kernel fill");
        } else {
            tex.fill_blit(&buf, &t, w, h).expect("blit");
        }
        assert_eq!(tex.read(None, Some(&t), w, h, k).expect("texture").1, want, "texture {optimized} {write}");
    }
    let narrow: Vec<u8> = data.iter().map(|&x| x as u8).collect();
    let b8 = tex.upload8(&narrow).expect("upload");
    assert_eq!(tex.read8(&b8, w, h, k).expect("u8").1, want, "u8 column");
}
