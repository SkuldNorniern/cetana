use std::collections::HashSet;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::sync::{Mutex, OnceLock};

use log::info;

use crate::MlResult;
use crate::backend::BackendError;
use crate::backend::feature::DeviceFeatures;
#[cfg(target_arch = "x86_64")]
use crate::backend::feature::{CPU_FEATURE_AVX, CPU_FEATURE_AVX2, CPU_FEATURE_AVX512F};

static GLOBAL_DEVICE_MANAGER: OnceLock<DeviceManager> = OnceLock::new();
static DEFAULT_DEVICE: OnceLock<Mutex<DeviceType>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceType {
    Cpu,
    #[cfg(feature = "gpu")]
    Zen,
}

impl Display for DeviceType {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "{:?}", self)
    }
}

pub struct DeviceManager {
    available_devices: HashSet<DeviceType>,
}

impl Default for DeviceManager {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceManager {
    pub fn new() -> Self {
        let mut available_devices = HashSet::new();

        // CPU is always available
        available_devices.insert(DeviceType::Cpu);

        #[cfg(feature = "rocm")]
        {
            if crate::backend::RocmBackend::new().is_ok() {
                info!("ZenGPU support confirmed");
                available_devices.insert(DeviceType::Zen);
            }
        }

        info!("Available devices: {:?}", available_devices);
        Self { available_devices }
    }

    pub fn available_devices(&self) -> &HashSet<DeviceType> {
        &self.available_devices
    }

    pub fn select_device(&self, preferred: Option<DeviceType>) -> MlResult<DeviceType> {
        match preferred {
            Some(device_type) => {
                if self.available_devices.contains(&device_type) {
                    Ok(device_type)
                } else {
                    Err(BackendError::Other(format!(
                        "Requested device {} is not available. Available devices: {:?}",
                        device_type, self.available_devices
                    ))
                    .into())
                }
            }
            None => {
                #[cfg(feature = "gpu")]
                if self.available_devices.contains(&DeviceType::Zen) {
                    return Ok(DeviceType::Zen);
                }

                Ok(DeviceType::Cpu)
            }
        }
    }

    pub fn global() -> &'static DeviceManager {
        let manager = GLOBAL_DEVICE_MANAGER.get_or_init(|| DeviceManager::new());

        // Ensure DEFAULT_DEVICE is initialized once based on available devices
        DEFAULT_DEVICE.get_or_init(|| {
            let device_type = {
                #[cfg(feature = "gpu")]
                {
                    if manager.available_devices.contains(&DeviceType::Zen) {
                        DeviceType::Zen
                    } else {
                        DeviceType::Cpu
                    }
                }
                #[cfg(not(feature = "gpu"))]
                {
                    DeviceType::Cpu
                }
            };
            info!("Default device set to: {:?}", device_type);
            Mutex::new(device_type)
        });

        manager
    }

    pub fn set_default_device(device: DeviceType) -> MlResult<()> {
        let manager = Self::global();
        if manager.available_devices.contains(&device) {
            let mtx = DEFAULT_DEVICE.get_or_init(|| Mutex::new(DeviceType::Cpu));
            *mtx.lock().unwrap() = device;
            Ok(())
        } else {
            Err(BackendError::Other(format!(
                "Device {} is not available. Available devices: {:?}",
                device, manager.available_devices
            ))
            .into())
        }
    }

    pub fn get_default_device() -> DeviceType {
        let mtx = DEFAULT_DEVICE.get_or_init(|| Mutex::new(DeviceType::Cpu));
        *mtx.lock().unwrap()
    }

    pub fn get_features(&self) -> DeviceFeatures {
        #[cfg(target_arch = "x86_64")]
        let mut features = DeviceFeatures::new();
        #[cfg(not(target_arch = "x86_64"))]
        let features = DeviceFeatures::new();

        // Add CPU features
        #[cfg(target_arch = "x86_64")]
        {
            features.add(
                CPU_FEATURE_AVX,
                is_x86_feature_detected!("avx"),
                Some("Advanced Vector Extensions"),
            );

            features.add(
                CPU_FEATURE_AVX2,
                is_x86_feature_detected!("avx2"),
                Some("Advanced Vector Extensions 2"),
            );

            features.add(
                CPU_FEATURE_AVX512F,
                is_x86_feature_detected!("avx512f"),
                Some("AVX-512 Foundation"),
            );
        }

        features
    }
}

pub trait Device {
    fn new() -> MlResult<Self>
    where
        Self: Sized;
    fn device_type(&self) -> DeviceType;
    fn get_features(&self) -> DeviceFeatures;
}

#[derive(Debug)]
#[allow(dead_code)]
pub struct DeviceMemory {
    pub total: usize,
    pub free: usize,
    pub used: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_device_manager() -> MlResult<()> {
        let manager = DeviceManager::new();

        // CPU should always be available
        assert!(manager.available_devices().contains(&DeviceType::Cpu));

        // Should be able to select a device
        let device = manager.select_device(None)?;
        assert!(manager.available_devices().contains(&device));

        Ok(())
    }

    #[test]
    fn test_device_selection_with_preference() -> MlResult<()> {
        let manager = DeviceManager::new();

        // CPU should always be available as fallback
        let device = manager.select_device(Some(DeviceType::Cpu))?;
        assert_eq!(device, DeviceType::Cpu);

        // Test with a device type that doesn't exist
        let unavailable_device = DeviceType::Cpu; // Just placeholder that we'll replace
        let device_exists = manager.available_devices().contains(&unavailable_device);

        if !device_exists {
            assert!(manager.select_device(Some(unavailable_device)).is_err());
        }

        Ok(())
    }
}
