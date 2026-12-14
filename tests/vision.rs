use brain::vision::Encoder;
use std::path::Path;

#[test]
fn incompatible_checkpoints_are_rejected() {
    let dir = std::env::temp_dir().join(format!("brain-vision-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let file = dir.join("model.safetensors");
    std::fs::write(&file, [0; 16]).unwrap();
    assert!(Encoder::load(&dir).is_err());
    std::fs::File::create(&file)
        .unwrap()
        .set_len(10_241_912)
        .unwrap();
    assert!(Encoder::load(&dir).is_err());
    std::fs::remove_file(file).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
#[ignore = "requires scripts/vision.sh"]
fn held_coordinates_match_timm_on_a_fixed_crop() {
    let encoder = Encoder::load(Path::new(".local/vision")).unwrap();
    // A 224 by 224 crop. Pixel values wrap modulo 256.
    let image = image::RgbImage::from_fn(256, 256, |x, y| {
        let x = x.saturating_sub(16);
        let y = y.saturating_sub(16);
        image::Rgb([
            (x * 3 + y * 7) as u8,
            (x * x + 17) as u8,
            ((y / 8) ^ x) as u8,
        ])
    });
    let result = encoder.encode(&image).unwrap();
    let feature = result.values();
    assert_eq!(feature.len(), 1024);
    assert!((feature.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 1e-5);
    assert!((feature.iter().sum::<f32>() / 1024. - 0.003512013).abs() < 2e-6);
    for (j, target) in [
        (638, 0.26088062),
        (368, 0.2037109),
        (137, 0.16093339),
        (196, 0.14661671),
        (914, 0.14313023),
        (358, 0.13948111),
        (850, 0.13277842),
        (290, 0.12657389),
    ] {
        assert!(
            (feature[j] - target).abs() < 3e-5,
            "feature {j}: {}",
            feature[j]
        );
    }
    assert!(encoder.encode(&image::RgbImage::new(0, 1)).is_err());
    let thin = encoder.encode(&image::RgbImage::new(4096, 1)).unwrap();
    assert!(thin.values().iter().all(|x| x.is_finite()));
}
