//! # vecdex
//!
//! Approximate nearest neighbor search over dense vectors using HNSW graphs,
//! with hand written AVX2/FMA distance kernels and zero dependencies.
//!
//! ```
//! use vecdex::{Index, Metric, Params};
//!
//! let mut index = Index::new(3, Metric::L2, Params::default());
//! index.add(&[1.0, 0.0, 0.0]).unwrap();
//! index.add(&[0.0, 1.0, 0.0]).unwrap();
//! index.add(&[0.9, 0.1, 0.0]).unwrap();
//!
//! let hits = index.search(&[1.0, 0.05, 0.0], 2, 32).unwrap();
//! assert_eq!(hits[0].id, 0);
//! assert_eq!(hits[1].id, 2);
//! ```

pub mod data;
pub mod distance;
mod index;
mod persist;
mod rng;

pub use distance::{Kernel, Metric};
pub use index::{Error, Index, Neighbor, Params};
pub use rng::Rng;
