//! Demo binary: exact vs IVF search on a toy 2D dataset.
use vector_search::{FlatIndex, IvfFlatIndex};

fn main() {
    let data: Vec<(u64, Vec<f32>)> = vec![
        (1, vec![1.0, 0.0]),
        (2, vec![1.0, 0.05]),
        (3, vec![1.0, -0.05]),
        (4, vec![0.0, 1.0]),
        (5, vec![0.05, 1.0]),
        (6, vec![-0.05, 1.0]),
    ];

    let mut flat = FlatIndex::new(2);
    for (id, v) in &data {
        flat.add(*id, v);
    }
    let ivf = IvfFlatIndex::build(&data, 2, 2, 20, 42);

    let query = [1.0f32, 0.02];
    println!("[vector-search] flat top3: {:?}", flat.search(&query, 3));
    println!(
        "[vector-search] ivf  top3 (nprobe=1): {:?}",
        ivf.search(&query, 3, 1)
    );
    println!(
        "[vector-search] ivf  top3 (nprobe=2): {:?}",
        ivf.search(&query, 3, 2)
    );
}
