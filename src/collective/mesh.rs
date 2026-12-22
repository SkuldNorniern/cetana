use super::error::{CollectiveError, CollectiveResult};
use super::group::ProcessGroup;

/// One rank's place in a data × pipeline × tensor grid of in-process ranks, with a group for
/// each axis. Rank `(d * pp + p) * tp + t` has data index `d`, stage `p` and tensor index `t`;
/// a group joins the ranks that differ only along its axis, ordered by their index on it.
#[derive(Clone)]
pub struct Mesh {
    rank: usize,
    coords: [usize; 3],
    dp: ProcessGroup,
    pp: ProcessGroup,
    tp: ProcessGroup,
}

impl Mesh {
    /// One mesh per rank of a `dp * pp * tp` world inside this process, to be driven from
    /// separate threads, in rank order.
    pub fn local(dp: usize, pp: usize, tp: usize) -> CollectiveResult<Vec<Mesh>> {
        let sizes = [dp, pp, tp];
        if sizes.contains(&0) {
            return Err(CollectiveError::BadWorldSize {
                world_size: dp * pp * tp,
            });
        }
        let world = dp * pp * tp;
        let mut slots: Vec<[Option<ProcessGroup>; 3]> =
            (0..world).map(|_| [None, None, None]).collect();
        let stride = [pp * tp, tp, 1];
        for axis in 0..3 {
            let rank_of =
                |coords: [usize; 3]| coords[0] * stride[0] + coords[1] * stride[1] + coords[2];
            for fixed in 0..world {
                let coords = [fixed / stride[0], fixed / stride[1] % pp, fixed % tp];
                if coords[axis] != 0 {
                    continue;
                }
                let groups = ProcessGroup::local(sizes[axis])?;
                for (at, group) in groups.into_iter().enumerate() {
                    let mut member = coords;
                    member[axis] = at;
                    slots[rank_of(member)][axis] = Some(group);
                }
            }
        }
        slots
            .into_iter()
            .enumerate()
            .map(
                |(rank, [dp_group, pp_group, tp_group])| match (dp_group, pp_group, tp_group) {
                    (Some(dp_group), Some(pp_group), Some(tp_group)) => Ok(Mesh {
                        rank,
                        coords: [rank / stride[0], rank / stride[1] % pp, rank % tp],
                        dp: dp_group,
                        pp: pp_group,
                        tp: tp_group,
                    }),
                    _ => Err(CollectiveError::GroupClosed),
                },
            )
            .collect()
    }

    /// Rank in the whole mesh.
    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.dp.world_size() * self.pp.world_size() * self.tp.world_size()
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
    pub fn dp(&self) -> &ProcessGroup {
        &self.dp
    }

    /// Ranks holding the other stages of this replica and shard.
    pub fn pp(&self) -> &ProcessGroup {
        &self.pp
    }

    /// Ranks sharing each layer of this replica and stage.
    pub fn tp(&self) -> &ProcessGroup {
        &self.tp
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;
    use crate::collective::ReduceOp;
    use crate::device::Device;
    use crate::tensor::Tensor;

    #[test]
    fn axes_group_the_ranks_that_differ_along_them() {
        let meshes = Mesh::local(2, 2, 2).unwrap();
        let sums: Vec<[f32; 3]> = thread::scope(|scope| {
            let handles: Vec<_> = meshes
                .into_iter()
                .map(|mesh| {
                    scope.spawn(move || {
                        let cpu = Device::cpu();
                        let me = Tensor::from_vec(vec![mesh.rank() as f32], &[1], &cpu).unwrap();
                        let sum = |group: &ProcessGroup| {
                            let total = group.all_reduce(&me, ReduceOp::Sum).unwrap();
                            total.to_vec::<f32>().unwrap()[0]
                        };
                        assert_eq!(mesh.dp().rank(), mesh.dp_rank());
                        assert_eq!(mesh.pp().rank(), mesh.pp_rank());
                        assert_eq!(mesh.tp().rank(), mesh.tp_rank());
                        assert_eq!(
                            (mesh.dp_rank() * 2 + mesh.pp_rank()) * 2 + mesh.tp_rank(),
                            mesh.rank()
                        );
                        [sum(mesh.dp()), sum(mesh.pp()), sum(mesh.tp())]
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (rank, [dp, pp, tp]) in sums.into_iter().enumerate() {
            assert_eq!(dp, (rank % 4 + rank % 4 + 4) as f32);
            assert_eq!(pp, (2 * (rank - rank / 2 % 2 * 2) + 2) as f32);
            assert_eq!(tp, (2 * (rank - rank % 2) + 1) as f32);
        }
        assert!(Mesh::local(2, 0, 1).is_err());
    }
}
