#include <chrono>
#include <cstdio>
#include <string>

#include "inference/event_cadence.h"

namespace {
using clock = std::chrono::system_clock;
using std::chrono::seconds;

int failures = 0;

void check(bool condition, const std::string& contract)
{
  if (condition)
    return;
  ++failures;
  std::fprintf(stderr, "FAIL: %s\n", contract.c_str());
}

clock::time_point at_seconds(int seconds_from_epoch)
{
  return clock::time_point{ seconds(seconds_from_epoch) };
}

void first_frame_is_candidate_and_boundary_is_inclusive()
{
  constexpr int third = 3;
  event_cadence cadence(10);
  const auto start = at_seconds(100);

  check(cadence.is_candidate(detection_kind::person, 1, start),
    "the first frame of a key is a candidate");
  check(!cadence.is_candidate(detection_kind::person, 1, start + seconds(third)),
    "a frame before the interval is not a candidate");
  check(cadence.is_candidate(detection_kind::person, 1, start + seconds(10)),
    "a frame exactly at the interval is a candidate");
  check(!cadence.is_candidate(detection_kind::person, 1, start + seconds(15)),
    "the interval restarts from the last candidate");
}

void keys_are_independent_by_kind_and_track()
{
  event_cadence cadence(10);
  const auto start = at_seconds(200);

  check(cadence.is_candidate(detection_kind::person, 1, start),
    "first frame of person track 1");
  check(cadence.is_candidate(detection_kind::face, 1, start),
    "face with the same track_id has its own key");
  check(cadence.is_candidate(detection_kind::person, 2, start),
    "another track_id has its own key");
  check(!cadence.is_candidate(detection_kind::person, 1, start + seconds(2)),
    "the original key is still in its window");
}

void faces_share_the_parent_key_but_unassociated_plates_use_their_slot()
{
  // The embedding-cache bbox slot is not part of the key for a face: two faces of one person
  // share their parent's key, as they share DetectionDebouncer in VmsAnalytics. An unassociated
  // plate has track_id 0 and no parent identity, so its slot keeps it apart from other plates.
  event_cadence cadence(10);
  const auto start = at_seconds(300);
  constexpr int64_t firstPlateSlot = 11;
  constexpr int64_t secondPlateSlot = 22;

  check(cadence.is_candidate(detection_kind::face, 42, start),
    "first face of a parent track is a candidate");
  check(!cadence.is_candidate(detection_kind::face, 42, start),
    "a second face of the same parent track in the same frame is not a candidate");
  check(cadence.is_candidate(detection_kind::license_plate, 0, start, firstPlateSlot),
    "first unassociated plate is a candidate");
  check(cadence.is_candidate(detection_kind::license_plate, 0, start, secondPlateSlot),
    "an unassociated plate in another slot is not blocked by the first");
  check(!cadence.is_candidate(detection_kind::license_plate, 0, start, firstPlateSlot),
    "the same unassociated plate slot in the same frame is not a candidate");
  check(cadence.is_candidate(detection_kind::license_plate, 42, start, firstPlateSlot),
    "an associated plate has its own parent-track key");
  check(!cadence.is_candidate(detection_kind::license_plate, 42, start, secondPlateSlot),
    "the slot does not split associated plates");
}

void zero_interval_makes_every_frame_a_candidate_without_state()
{
  event_cadence cadence(0);
  const auto start = at_seconds(400);

  check(cadence.is_candidate(detection_kind::person, 1, start),
    "every frame is a candidate with interval 0");
  check(cadence.is_candidate(detection_kind::person, 1, start),
    "a repeated frame is still a candidate with interval 0");
  check(cadence.tracked_count() == 0,
    "interval 0 keeps no per-track state");
}

void backwards_clock_does_not_produce_or_move_a_candidate()
{
  event_cadence cadence(10);
  const auto start = at_seconds(500);

  check(cadence.is_candidate(detection_kind::person, 1, start),
    "first frame is a candidate");
  check(!cadence.is_candidate(detection_kind::person, 1, start - seconds(3)),
    "a frame with a timestamp before the last candidate is not a candidate");
  check(!cadence.is_candidate(detection_kind::person, 1, start + seconds(9)),
    "the backwards frame did not move the stored time");
  check(cadence.is_candidate(detection_kind::person, 1, start + seconds(10)),
    "the normal window still ends at the originally stored time");
}

void stale_entries_are_evicted_every_256_calls()
{
  constexpr uint32_t calls_per_eviction = 256;
  event_cadence cadence(1);
  const auto start = at_seconds(600);
  const auto later = start + seconds(20);

  check(cadence.is_candidate(detection_kind::person, 1, start), "seed a key that will go stale");
  check(cadence.is_candidate(detection_kind::person, 2, later),
    "another key becomes the second entry");
  // The seeding calls are two of the counter; 253 more reach 255 without a scan.
  for (uint32_t i = 2; i < calls_per_eviction - 1; ++i)
    cadence.is_candidate(detection_kind::person, 2, later);
  check(cadence.tracked_count() == 2,
    "the scan has not run before the 256th call");

  cadence.is_candidate(detection_kind::person, 2, later);
  check(cadence.tracked_count() == 1,
    "the 256th call evicts the stale key");
}

void stale_entries_are_evicted_immediately_over_size_threshold()
{
  constexpr std::size_t max_entries = 1024;
  event_cadence cadence(1);
  const auto start = at_seconds(700);
  const auto later = start + seconds(20);

  for (int64_t track = 0; track < static_cast<int64_t>(max_entries); ++track)
    check(cadence.is_candidate(detection_kind::person, track, start),
      "each fresh track seeds the map");
  check(cadence.tracked_count() == max_entries, "the map is at the size threshold");

  check(cadence.is_candidate(detection_kind::person, static_cast<int64_t>(max_entries), later),
    "a new track beyond the threshold is a candidate");
  check(cadence.tracked_count() == max_entries + 1,
    "the map is now over the threshold");

  check(cadence.is_candidate(detection_kind::person, static_cast<int64_t>(max_entries) + 1, later),
    "the next call triggers the immediate scan");
  check(cadence.tracked_count() == 2,
    "all stale keys are gone while the two live ones remain");
}
}

int main()
{
  first_frame_is_candidate_and_boundary_is_inclusive();
  keys_are_independent_by_kind_and_track();
  faces_share_the_parent_key_but_unassociated_plates_use_their_slot();
  zero_interval_makes_every_frame_a_candidate_without_state();
  backwards_clock_does_not_produce_or_move_a_candidate();
  stale_entries_are_evicted_every_256_calls();
  stale_entries_are_evicted_immediately_over_size_threshold();

  if (failures != 0)
  {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("event_cadence: all checks passed\n");
  return 0;
}
