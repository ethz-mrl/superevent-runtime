#pragma once

/// @file Convenience umbrella header pulling in every event loader. The backend-specific headers
/// are empty unless the corresponding dependency was enabled at configure time, so including this
/// unconditionally is safe.

#include "superevent/event_loaders/event_loader_interface.hpp"
#include "superevent/event_loaders/csv_event_loader.hpp"
#include "superevent/event_loaders/hdf5_event_loader.hpp"
#include "superevent/event_loaders/synced_raw_event_loader.hpp"
#include "superevent/event_loaders/multi_cam_event_loader.hpp"
