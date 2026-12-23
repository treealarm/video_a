#include "event_cadence.h"

namespace {
// Matches DetectionDebouncer in VmsAnalytics: a key idle for ten windows is gone for good.
constexpr int kEvictAfterWindows = 10;
// A full map scan in the per-frame hot path is not worth doing on every call; the scan runs every
// kEvictEveryCalls calls, and immediately when the map has grown past kMaxEntries.
constexpr uint32_t kEvictEveryCalls = 256;
constexpr std::size_t kMaxEntries = 1024;
}

event_cadence::event_cadence(uint32_t interval_sec)
  : m_interval_sec(interval_sec)
{
}

bool event_cadence::is_candidate(
  detection_kind kind, int64_t track_id, std::chrono::system_clock::time_point captured_at,
  int64_t embedding_slot)
{
  if (m_interval_sec == 0)
    return true;

  if (m_last_candidate.size() > kMaxEntries || ++m_calls_since_evict >= kEvictEveryCalls)
  {
    evict_stale(captured_at);
    m_calls_since_evict = 0;
  }

  const bool untracked_plate =
    kind == detection_kind::license_plate && track_id == 0;
  const key k{ kind, track_id, untracked_plate ? embedding_slot : 0 };
  const auto it = m_last_candidate.find(k);
  // A clock that went backwards yields a negative difference, which is below the interval --
  // the same way DetectionDebouncer treats it: no candidate, stored time unchanged.
  if (it != m_last_candidate.end()
      && captured_at - it->second < std::chrono::seconds(m_interval_sec))
    return false;

  m_last_candidate[k] = captured_at;
  return true;
}

void event_cadence::evict_stale(std::chrono::system_clock::time_point now)
{
  const auto max_idle = std::chrono::seconds(m_interval_sec) * kEvictAfterWindows;
  for (auto it = m_last_candidate.begin(); it != m_last_candidate.end();)
  {
    if (now - it->second > max_idle)
      it = m_last_candidate.erase(it);
    else
      ++it;
  }
}
