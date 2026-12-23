#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>

#include "detection.h"

// Decides which frames of a track may become a persisted event. The first frame of each
// (kind, track_id) is a candidate; afterwards a frame is one only when at least interval_sec has
// passed since the previous candidate. The key matches VmsAnalytics' DetectionDebouncer: face and
// associated plate detections share their parent track_id, so the embedding-cache bbox slot is
// deliberately not part of their key. Unassociated plates all have track_id 0 and have no parent
// identity, so for LICENSE_PLATE with track_id 0 the slot separates them instead of making every
// plate on the camera share one window. interval_sec == 0 makes every frame a candidate and keeps
// no state, for callers that do not debounce (offline passes).
class event_cadence {
public:
  event_cadence() = default;
  explicit event_cadence(uint32_t interval_sec);

  // embedding_slot is only used for an unassociated plate (LICENSE_PLATE with track_id 0).
  bool is_candidate(detection_kind kind, int64_t track_id,
    std::chrono::system_clock::time_point captured_at, int64_t embedding_slot = 0);

  // Number of keys currently tracked; exposed for the policy test.
  std::size_t tracked_count() const noexcept { return m_last_candidate.size(); }

private:
  using key = std::tuple<detection_kind, int64_t, int64_t>;

  void evict_stale(std::chrono::system_clock::time_point now);

  uint32_t m_interval_sec = 0;
  std::map<key, std::chrono::system_clock::time_point> m_last_candidate;
  uint32_t m_calls_since_evict = 0;
};
