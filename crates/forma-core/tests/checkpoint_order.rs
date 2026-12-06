use forma_core::Scene;

#[test]
fn evicts_least_recently_saved_checkpoint_instead_of_alphabetical_first() {
    let mut scene = Scene::new();
    scene.checkpoint("z-oldest");
    scene.checkpoint("y-next");
    for index in 0..62 {
        scene.checkpoint(&format!("a-{index:02}"));
    }
    scene.checkpoint("z-oldest"); // Overwriting refreshes its place.
    scene.checkpoint("new");
    assert!(scene.rollback("y-next").is_err());
    scene.rollback("z-oldest").unwrap();
    scene.rollback("a-00").unwrap();
    scene.rollback("new").unwrap();
}
