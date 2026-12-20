use std::slice::{Iter, IterMut};

use super::error::NnResult;
use super::module::Module;
use crate::autodiff::Var;

/// Modules of one type held by index, such as the blocks of a transformer. Parameters are
/// named by position, such as `3.attn.qkv.weight`. The forward pass applies the modules in
/// order, each to the output of the last.
#[derive(Debug, Default)]
pub struct ModuleList<M> {
    items: Vec<M>,
}

impl<M> ModuleList<M> {
    /// Empty list.
    pub fn new() -> ModuleList<M> {
        ModuleList { items: Vec::new() }
    }

    /// Append a module.
    pub fn push(&mut self, module: M) {
        self.items.push(module);
    }

    /// Number of modules.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// True when there are no modules.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The module at `index`.
    pub fn get(&self, index: usize) -> Option<&M> {
        self.items.get(index)
    }

    /// The modules in order.
    pub fn iter(&self) -> Iter<'_, M> {
        self.items.iter()
    }

    /// The modules in order, mutably.
    pub fn iter_mut(&mut self) -> IterMut<'_, M> {
        self.items.iter_mut()
    }
}

impl<M> FromIterator<M> for ModuleList<M> {
    fn from_iter<I: IntoIterator<Item = M>>(iter: I) -> Self {
        ModuleList {
            items: iter.into_iter().collect(),
        }
    }
}

impl<M: Module> Module for ModuleList<M> {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let mut current = x.clone();
        for item in &self.items {
            current = item.forward(&current)?;
        }
        Ok(current)
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        self.items
            .iter()
            .enumerate()
            .map(|(index, item)| (index.to_string(), item as &dyn Module))
            .collect()
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        self.items
            .iter_mut()
            .enumerate()
            .map(|(index, item)| (index.to_string(), item as &mut dyn Module))
            .collect()
    }
}
