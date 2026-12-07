//! Schema selection through the portable Float32 mirror declarations.

#[path = "../../../scripts/catalog/physical_mirror_port_schemas.rs"]
mod fixture;

#[test]
fn physical_mirror_port_schemas() {
    fixture::run();
}
