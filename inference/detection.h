#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

enum class detection_kind {
  person,
  face,
  vehicle,
  license_plate,
};

// Normalized (0..1) bounding box relative to the full frame for primary/plate results, or
// relative to the parent person crop for raw face_detector output (composed to full-frame in
// the pipeline before emit).
struct bbox_t {
  float x = 0;
  float y = 0;
  float width = 0;
  float height = 0;
};

struct raw_detection {
  detection_kind kind = detection_kind::person;
  float confidence = 0.0f;
  bbox_t bbox;
};

struct tracked_detection {
  int64_t track_id = 0;
  detection_kind kind = detection_kind::person;
  float confidence = 0.0f;
  bbox_t bbox;
};

struct final_detection {
  int64_t track_id = 0;
  detection_kind kind = detection_kind::person;
  float confidence = 0.0f;
  // Always normalized to the FULL frame (0..1), for every kind — face bboxes are composed back
  // from their parent person-crop space before ending up here; plates are already full-frame.
  bbox_t bbox;
  std::chrono::system_clock::time_point detected_at;
  std::optional<std::string> recognized_text;
  std::optional<float> text_confidence;
  // Present only on event-candidate frames: always for face/license_plate, and for person/vehicle
  // only under attach_debug_crops.
  std::vector<uint8_t> crop_jpeg;
  // L2-normalized appearance embedding for re-identification. Present only on the frame it was
  // freshly recomputed (START / interval); empty on all other frames.
  std::vector<float> embedding;
  // True only together with a non-empty `embedding` on the frame it was freshly recomputed.
  bool embedding_is_fresh = false;
  // The embedder's model_id() when `embedding` is set: which space the vector belongs to.
  std::string embedding_model;
  // True on a frame the worker selected as a candidate for a persisted event: the first frame of
  // the track and then at most one per WatchRequest.event_interval_sec.
  bool event_candidate = false;
  // Embedding-cache slot: 0 for person/vehicle, quantized bbox for face/license_plate so distinct
  // faces/plates sharing a parent track_id keep separate cached vectors.
  int64_t embedding_slot = 0;
};
