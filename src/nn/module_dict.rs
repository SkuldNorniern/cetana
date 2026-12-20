use super::error::{NnError, NnResult};
use super::module::Module;
use crate::autodiff::Var;

/// Modules of one type held by name, such as the heads of a multi-task model. Parameters
/// are prefixed with the module's name. The forward pass applies the modules in insertion
/// order, each to the output of the last.
#[derive(Debug, Default)]
pub struct ModuleDict<M> {
    items: Vec<(String, M)>,
}

impl<M> ModuleDict<M> {
    /// Empty dictionary.
    pub fn new() -> ModuleDict<M> {
        ModuleDict { items: Vec::new() }
    }

    /// Add `module` as `name`, replacing one of the same name. A name must be non-empty
    /// and contain no dot.
    pub fn insert(&mut self, name: &str, module: M) -> NnResult<()> {
        if name.is_empty() || name.contains('.') {
            return Err(NnError::InvalidConfig {
                module: "ModuleDict",
                field: "name",
            });
        }
        match self.items.iter_mut().find(|(own, _)| own == name) {
            Some((_, slot)) => *slot = module,
            None => self.items.push((name.to_string(), module)),
        }
        Ok(())
    }

    /// The module called `name`.
    pub fn get(&self, name: &str) -> Option<&M> {
        self.items
            .iter()
            .find(|(own, _)| own == name)
            .map(|(_, module)| module)
    }

    /// The module called `name`, mutably.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut M> {
        self.items
            .iter_mut()
            .find(|(own, _)| own == name)
            .map(|(_, module)| module)
    }

    /// Number of modules.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// True when there are no modules.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Names and modules in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &M)> {
        self.items
            .iter()
            .map(|(name, module)| (name.as_str(), module))
    }
}

impl<M: Module> Module for ModuleDict<M> {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let mut current = x.clone();
        for (_, item) in &self.items {
            current = item.forward(&current)?;
        }
        Ok(current)
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        self.items
            .iter()
            .map(|(name, item)| (name.clone(), item as &dyn Module))
            .collect()
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        self.items
            .iter_mut()
            .map(|(name, item)| (name.clone(), item as &mut dyn Module))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::nn::Linear;

    #[test]
    fn parameters_carry_names_and_dotted_names_are_rejected() {
        let cpu = Device::cpu();
        let mut dict = ModuleDict::new();
        dict.insert(
            "encoder",
            Linear::new(2, 3, true, 1, DType::F32, &cpu).unwrap(),
        )
        .unwrap();
        dict.insert(
            "head",
            Linear::new(3, 1, false, 2, DType::F32, &cpu).unwrap(),
        )
        .unwrap();
        let names: Vec<String> = dict.parameters().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["encoder.weight", "encoder.bias", "head.weight"]);
        assert!(
            dict.insert(
                "a.b",
                Linear::new(1, 1, false, 1, DType::F32, &cpu).unwrap()
            )
            .is_err()
        );
        assert!(dict.get("head").is_some() && dict.get("other").is_none());
        let state = dict.state_dict();
        dict.load_state_dict(&state).unwrap();
    }
}
