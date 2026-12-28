use super::error::{CollectiveFault, ConfigField, DistributedResult};
use super::group::Group;

/// One rank's place in a data × pipeline × tensor grid over a group, with a group for each
/// axis. Rank `(d * pp + p) * tp + t` has data index `d`, stage `p` and tensor index `t`; a
/// group joins the ranks that differ only along its axis, ordered by their index on it.
#[derive(Clone)]
pub struct Mesh {
    rank: usize,
    coords: [usize; 3],
    dp: Group,
    pp: Group,
    tp: Group,
}

impl Mesh {
    /// Split `group`, of `dp * pp * tp` ranks, into the three axes. Every rank of `group`
    /// must call it, in the same order as its other splits.
    pub fn new(group: &Group, dp: usize, pp: usize, tp: usize) -> DistributedResult<Mesh> {
        if dp == 0
            || pp == 0
            || tp == 0
            || dp.checked_mul(pp).and_then(|n| n.checked_mul(tp)) != Some(group.size())
        {
            return Err(CollectiveFault::BadConfig {
                field: ConfigField::Mesh,
            }
            .into());
        }
        let rank = group.rank();
        let coords = [rank / (pp * tp), rank / tp % pp, rank % tp];
        let [d, p, t] = coords;
        Ok(Mesh {
            rank,
            coords,
            dp: group.split(p * tp + t)?,
            pp: group.split(d * tp + t)?,
            tp: group.split(d * pp + p)?,
        })
    }

    /// Rank in the whole mesh.
    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn size(&self) -> usize {
        self.dp.size() * self.pp.size() * self.tp.size()
    }

    /// Index among the data-parallel replicas.
    pub fn dp_rank(&self) -> usize {
        self.coords[0]
    }

    /// Pipeline stage.
    pub fn pp_rank(&self) -> usize {
        self.coords[1]
    }

    /// Index within the tensor-parallel group.
    pub fn tp_rank(&self) -> usize {
        self.coords[2]
    }

    /// Ranks holding the same shard on other replicas.
    pub fn dp(&self) -> &Group {
        &self.dp
    }

    /// Ranks holding the other stages of this replica and shard.
    pub fn pp(&self) -> &Group {
        &self.pp
    }

    /// Ranks sharing each layer of this replica and stage.
    pub fn tp(&self) -> &Group {
        &self.tp
    }
}

#[cfg(test)]
mod tests {
    use super::super::ReduceOp;
    use super::super::group::tests::run_join;
    use super::*;
    use crate::device::Device;
    use crate::tensor::Tensor;

    #[test]
    fn axes_group_the_ranks_that_differ_along_them() {
        let sums = run_join(2, 4, 2, |group| {
            let mesh = Mesh::new(&group, 2, 2, 2).unwrap();
            let cpu = Device::cpu();
            let me = Tensor::from_vec(vec![mesh.rank() as f32], &[1], &cpu).unwrap();
            let sum = |group: &Group| {
                let total = group.all_reduce(&me, ReduceOp::Sum).wait().unwrap();
                total.to_vec::<f32>().unwrap()[0]
            };
            assert_eq!(mesh.dp().rank(), mesh.dp_rank());
            assert_eq!(mesh.pp().rank(), mesh.pp_rank());
            assert_eq!(mesh.tp().rank(), mesh.tp_rank());
            assert!(Mesh::new(&group, 2, 3, 1).is_err());
            [sum(mesh.dp()), sum(mesh.pp()), sum(mesh.tp())]
        });
        for (rank, [dp, pp, tp]) in sums.into_iter().enumerate() {
            assert_eq!(dp, (rank % 4 + rank % 4 + 4) as f32);
            assert_eq!(pp, (2 * (rank - rank / 2 % 2 * 2) + 2) as f32);
            assert_eq!(tp, (2 * (rank - rank % 2) + 1) as f32);
        }
    }
}
