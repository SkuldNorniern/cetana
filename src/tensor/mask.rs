use super::dense::Tensor;
use super::error::TensorResult;
use crate::device::Device;

impl Tensor {
    /// Bool `[rows, cols]` tensor, true where `col - row <= diagonal` when `lower`, else
    /// where `col - row >= diagonal`.
    pub fn triangle_mask(
        rows: usize,
        cols: usize,
        diagonal: isize,
        lower: bool,
        device: &Device,
    ) -> TensorResult<Tensor> {
        let keep: Vec<bool> = (0..rows * cols)
            .map(|i| {
                let offset = (i % cols) as isize - (i / cols) as isize;
                if lower {
                    offset <= diagonal
                } else {
                    offset >= diagonal
                }
            })
            .collect();
        Tensor::from_vec(keep, &[rows, cols], device)
    }

    /// This tensor with the scalar `fill` where the bool `mask` is true; the mask
    /// broadcasts against this tensor.
    pub fn masked_fill(&self, mask: &Tensor, fill: f64) -> TensorResult<Tensor> {
        let fill = Tensor::full(&[1], fill, self.dtype(), &self.device())?;
        mask.select(&fill, self)
    }

    fn triangle(&self, diagonal: isize, lower: bool) -> TensorResult<Tensor> {
        let dims = self.dims();
        let rank = dims.len();
        let (rows, cols) = if rank >= 2 {
            (dims[rank - 2], dims[rank - 1])
        } else {
            (1, dims.first().copied().unwrap_or(1))
        };
        let mask = Tensor::triangle_mask(rows, cols, diagonal, lower, &self.device())?;
        let zero = Tensor::full(&[1], 0.0, self.dtype(), &self.device())?;
        mask.select(self, &zero)
    }

    /// Lower triangle of the last two dimensions, the rest zero; `diagonal` is the
    /// last kept diagonal, zero for the main one.
    pub fn tril(&self, diagonal: isize) -> TensorResult<Tensor> {
        self.triangle(diagonal, true)
    }

    /// Upper triangle of the last two dimensions, the rest zero; `diagonal` is the
    /// first kept diagonal, zero for the main one.
    pub fn triu(&self, diagonal: isize) -> TensorResult<Tensor> {
        self.triangle(diagonal, false)
    }
}
