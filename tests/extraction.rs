use brain::research::reader::Extractor;

#[test]
#[ignore = "run scripts/reader.sh first and test in release mode"]
fn spans_and_no_answer_match_independent_forward_pass() {
    let model = Extractor::load(std::path::Path::new(".local/reader")).unwrap();
    let p = "The telescope was built in Marseille in 1924.";
    for (q, passage, expected, margin) in [
        ("Where was the telescope built?", p, "Marseille", 13.336472),
        ("Who built the telescope?", p, "Marseille", -0.97405624),
        (
            "What does melatonin do?",
            "Melatonin is a hormone produced by the pineal gland. It regulates the sleep-wake cycle in humans.",
            "regulates the sleep-wake cycle",
            14.040269,
        ),
        ("When did he leave the army?", p, "1924", -14.544467),
        (
            "Which city hosted the summit?",
            "More than 200 visitors came to the annual summit, held in São Paulo in early autumn.",
            "São Paulo",
            16.831104,
        ),
    ] {
        let s = model.read(q, passage).unwrap();
        assert_eq!(&passage[s.start..s.end], expected);
        assert!((s.margin - margin).abs() < 0.002, "{q} {s:?}");
        assert!(!s.truncated);
    }
    assert!(model.read("   ", p).is_none());
    assert!(model.read("Where?", "").is_none());
    assert!(model.read("When?", &"word ".repeat(14000)).is_none());
    let s = model
        .read(
            "Where was the telescope built?",
            &format!("{} {p}", "A mysterious device. ".repeat(102)),
        )
        .unwrap();
    assert_eq!(s.windows, 2);
    assert!(!s.truncated);
    assert!(s.margin > 0.);
}
