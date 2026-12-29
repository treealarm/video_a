#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <grpcpp/grpcpp.h>
#include <openvino/openvino.hpp>

#include "grpc_layer/analytics_service_impl.h"
#include "grpc_layer/detection_queue.h"
#include "grpc_layer/frame_analysis_service_impl.h"
#include "ffmpeg_log.h"
#include "logging.h"
#include "roi/roi_file_job.h"
#include "watch_manager.h"

namespace {
std::string require_env(const char* name)
{
  const char* v = std::getenv(name);
  if (!v || std::string(v).empty())
  {
    log()->critical("Required environment variable '{}' is not set", name);
    std::exit(1);
  }
  return v;
}

// Optional address a listener binds to. The gRPC server defaults to loopback because its only
// client is the sidecar beside it; a deployment that really needs another interface names it.
std::string env_or(const char* name, const char* fallback)
{
  const char* v = std::getenv(name);
  return (v && *v) ? std::string(v) : std::string(fallback);
}

// std::stoi would throw on a non-numeric value, aborting with no log line at all — the opposite of
// the critical+exit(1) contract every other startup check here follows. The range check matters
// just as much: a 0 or negative interval makes the pipeline's "embedding due" test always true,
// silently turning a once-per-interval ReID inference into one per person per sampled frame.
int require_env_int(const char* name, int min_value, int max_value)
{
  const std::string raw = require_env(name);
  int value = 0;
  const auto* const last = raw.data() + raw.size();
  const auto [parse_end, ec] = std::from_chars(raw.data(), last, value);
  if (ec != std::errc{} || parse_end != last)
  {
    log()->critical("Environment variable '{}' must be an integer, got '{}'", name, raw);
    std::exit(1);
  }
  if (value < min_value || value > max_value)
  {
    log()->critical("Environment variable '{}' must be between {} and {}, got {}",
      name, min_value, max_value, value);
    std::exit(1);
  }
  return value;
}

// The OpenVINO device the models run on, checked against what this build and this machine
// actually have.
//
// Asked once, here, because of what the alternative did: every detector caught its own load
// failure, logged a line and left itself a stub, so a worker configured for a device it could not
// reach started up, ran, and found nothing -- indistinguishable from a quiet scene, and only one
// error line at startup to say otherwise.
//
// GPU needs more than the plugin being linked. It reaches the iGPU through OpenCL, so the host or
// the image has to carry Intel's compute runtime as well; get_available_devices() is the only
// thing that knows whether all of that lined up.
std::string require_inference_device()
{
  const std::string device = require_env("ANALYTICS_DEVICE");

  // AUTO, MULTI, HETERO and BATCH are not devices and are never enumerated: they are policies
  // that pick among the devices that are, and the family may carry the candidates after a colon
  // ("MULTI:GPU,CPU"). Checking one of them against get_available_devices() would reject a
  // configuration OpenVINO handles perfectly well -- and there is nothing here to check it
  // against, since choosing is the whole of what they do. Left to compile_model, which is the
  // only thing that knows whether the policy found anything.
  const std::string_view family(device.data(), std::min(device.find(':'), device.size()));
  for (const std::string_view virtual_device : { "AUTO", "MULTI", "HETERO", "BATCH" })
  {
    if (family == virtual_device)
      return device;
  }

  std::string available;
  try
  {
    ov::Core core;
    for (const std::string& found : core.get_available_devices())
    {
      // A device may be enumerated with an index -- "GPU.0" for the integrated one. Asking for
      // the family is how everyone writes it, so accept the prefix.
      if (found == device || found.rfind(device + ".", 0) == 0)
        return device;
      available += available.empty() ? found : ", " + found;
    }
  }
  catch (const std::exception& ex)
  {
    log()->critical("ANALYTICS_DEVICE='{}': {}", device, ex.what());
    std::exit(1);
  }
  log()->critical("ANALYTICS_DEVICE='{}' is not available here; this build offers: {}",
    device, available.empty() ? "nothing" : available);
  std::exit(1);
}

// Where video decoding runs, and the one place that decides it.
//
// The value is a list, not a switch: "auto" ends in the CPU and therefore always opens, while a
// named backend stands alone and a machine that cannot provide it fails to start. That is the
// difference worth having -- a deployment that asked for hardware and quietly got software is the
// failure this whole exercise exists to make visible, and it looks from the outside exactly like
// a service that merely burns CPU.
ta_roienc::DecodeDevice open_decode_device()
{
  const std::string choice = require_env("ANALYTICS_VIDEO_DECODER");

  ta_roienc::DecodeOrder selection;
  try
  {
    selection = ta_roienc::decode_order_from_name(choice);
  }
  catch (const std::exception& e)
  {
    log()->critical("ANALYTICS_VIDEO_DECODER: {}", e.what());
    std::exit(1);
  }

  ta_roienc::Fallible<ta_roienc::DecodeDevice> opened = ta_roienc::DecodeDevice::Opened(selection);
  if (!opened)
  {
    log()->critical("ANALYTICS_VIDEO_DECODER={}: {}", choice, opened.status().message());
    std::exit(1);
  }

  // Said whether or not anything was skipped, and said before the first frame: which device was
  // asked for is knowable now, which decoder libavcodec then agrees to is not (see frame_sampler).
  for (const std::string& skipped : opened.value().skipped())
    log()->info("video decoder: passed over {}", skipped);
  log()->info("video decoder: {}", opened.value().name());
  return opened.value();
}

// ---------------------------------------------------------------------------
// One-shot ROI pass over a file
//
// A second entry point rather than a second binary: it needs the same models, the same pipeline
// and the same decoder, and the only thing it does differently is where the frames come from and
// where they go. Selected by --roi-file; without it nothing below runs and the process is the
// server it has always been.
// ---------------------------------------------------------------------------

void print_roi_usage()
{
  std::fprintf(stderr,
    "usage: analytics-worker --roi-file INPUT --roi-grpc HOST:PORT [options]\n"
    "       analytics-worker --roi-file INPUT --detect-only [options]\n"
    "\n"
    "  Decodes INPUT, detects what is in it, and re-encodes it through roi-transcode-svc\n"
    "  spending the bits on the detected objects. Writes the video and a sidecar of the\n"
    "  regions that were asked for.\n"
    "\n"
    "  --detect-only          detect and write the sidecar only; no encoder, no --roi-grpc,\n"
    "                         and --regions stays boxes because the other forms are built\n"
    "                         on the way to the wire\n"
    "  --out PATH             output video (default: INPUT with .roi.mp4)\n"
    "  --boxes PATH           regions sidecar (default: INPUT with .boxes.json; '-' skips)\n"
    "  --detect-fps N         inference passes per second of content, 0 = every frame (2)\n"
    "  --classes LIST         person,face,vehicle,license_plate (all of them)\n"
    "  --min-confidence F     detector threshold (0.5)\n"
    "  --encoder NAME         auto | qsv | vaapi | nvenc | cpu (auto)\n"
    "  --codec NAME           h264 | h265 | same (same as the source)\n"
    "  --preset NAME          balanced | fastest | fast | slow | slowest (balanced)\n"
    "  --crf N                constant quantizer (encoder's own default)\n"
    "  --gop N                keyframe interval in frames (same as the source)\n"
    "  --background-qp N      how much worse the background gets, e.g. 6\n"
    "  --qp KIND=DELTA        per-kind QP override; omit to use the v3 ObjectPriority ladder\n"
    "  --pad F                soft rim as a fraction of the frame (halo), e.g. 0.02\n"
    "  --margin-px N          expand each box by N pixels (v3 default on the service: 8)\n"
    "  --min-roi-side N       expand boxes shorter than N on a side (service default: 64)\n"
    "  --max-qp-delta-per-frame N  limit QP jumps between frames (0 = off)\n"
    "  --target-bitrate N     outer-loop average bitrate ceiling in bits/sec (0 = CQP/CRF only)\n"
    "  --bitrate-overshoot F  allowed average overshoot fraction, e.g. 0.1\n"
    "  --max-regions N        upper bound on regions handed to the encoder\n"
    "  --regions boxes|mask|qp_map\n"
    "                         how the regions travel (boxes). mask: one 0..255 surface,\n"
    "                         no region budget. qp_map: signed QP per coding block — what\n"
    "                         the library builds internally; skips box→rects re-quantize\n"
    "  --mask-scale N         mask is 1/N of the frame; finer than the 32px block grid is\n"
    "                         bytes on the wire for nothing (8)\n"
    "  --qpmap PATH           write qp_map sidecar when --regions qp_map (default: INPUT\n"
    "                         with .qpmap.json; '-' skips)\n"
    "  --qpmap-block N        coding-block edge for qp_map; 0 = 16 for h264, 32 else (0)\n");
}

bool parse_classes(const std::string& list, std::vector<detection_kind>& out)
{
  size_t start = 0;
  while (start <= list.size())
  {
    const size_t comma = list.find(',', start);
    const std::string name = list.substr(start,
      comma == std::string::npos ? std::string::npos : comma - start);
    if (!name.empty())
    {
      if (name == "person")             out.push_back(detection_kind::person);
      else if (name == "face")          out.push_back(detection_kind::face);
      else if (name == "vehicle")       out.push_back(detection_kind::vehicle);
      else if (name == "license_plate" || name == "plate")
                                        out.push_back(detection_kind::license_plate);
      else
      {
        std::fprintf(stderr, "unknown detection class '%s'\n", name.c_str());
        return false;
      }
    }
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return !out.empty();
}

std::string default_sibling(const std::string& input, const char* suffix)
{
  std::filesystem::path p(input);
  p.replace_extension();
  return p.string() + suffix;
}

std::string absolute_path(const std::string& raw)
{
  std::error_code ec;
  const auto canon = std::filesystem::weakly_canonical(std::filesystem::path(raw), ec);
  return ec ? std::filesystem::absolute(raw).string() : canon.string();
}

int run_roi_cli(const std::vector<std::string>& args)
{
  roi_job_config cfg;
  std::string out_path;
  std::string boxes_path;
  std::string qpmap_path;
  double pad = 0;
  std::vector<std::pair<std::string, int32_t>> qp_overrides;

  const auto need_value = [&](size_t& i) -> const std::string* {
    if (i + 1 >= args.size())
    {
      std::fprintf(stderr, "%s needs a value\n", args[i].c_str());
      return nullptr;
    }
    return &args[++i];
  };

  for (size_t i = 0; i < args.size(); ++i)
  {
    const std::string& a = args[i];
    const std::string* v = nullptr;

    if (a == "--roi-file")            { if (!(v = need_value(i))) return 2; cfg.input_path = *v; }
    else if (a == "--detect-only")    { cfg.detect_only = true; }
    else if (a == "--roi-grpc")       { if (!(v = need_value(i))) return 2; cfg.encode.target = *v; }
    else if (a == "--out")            { if (!(v = need_value(i))) return 2; out_path = *v; }
    else if (a == "--boxes")          { if (!(v = need_value(i))) return 2; boxes_path = *v; }
    else if (a == "--qpmap")          { if (!(v = need_value(i))) return 2; qpmap_path = *v; }
    else if (a == "--qpmap-block")    { if (!(v = need_value(i))) return 2; cfg.qpmap_block = std::stoi(*v); }
    else if (a == "--detect-fps")     { if (!(v = need_value(i))) return 2; cfg.detect_fps = std::stod(*v); }
    else if (a == "--min-confidence") { if (!(v = need_value(i))) return 2; cfg.min_confidence = std::stof(*v); }
    else if (a == "--encoder")        { if (!(v = need_value(i))) return 2; cfg.encode.encoder = *v; }
    else if (a == "--codec")          { if (!(v = need_value(i))) return 2; cfg.encode.codec = *v; }
    else if (a == "--preset")         { if (!(v = need_value(i))) return 2; cfg.encode.preset = *v; }
    else if (a == "--crf")            { if (!(v = need_value(i))) return 2; cfg.encode.crf = std::stoi(*v); }
    else if (a == "--gop")            { if (!(v = need_value(i))) return 2; cfg.encode.gop = std::stoi(*v); }
    else if (a == "--max-regions")    { if (!(v = need_value(i))) return 2; cfg.encode.max_regions = std::stoi(*v); }
    else if (a == "--pad")            { if (!(v = need_value(i))) return 2; pad = std::stod(*v); }
    else if (a == "--mask-scale")     { if (!(v = need_value(i))) return 2; cfg.mask_scale = std::stoi(*v); }
    else if (a == "--regions")
    {
      if (!(v = need_value(i))) return 2;
      if (*v == "boxes")      cfg.regions = roi_region_form::boxes;
      else if (*v == "mask")  cfg.regions = roi_region_form::mask;
      else if (*v == "qp_map") cfg.regions = roi_region_form::qp_map;
      else
      {
        std::fprintf(stderr, "--regions wants boxes, mask, or qp_map, got '%s'\n", v->c_str());
        return 2;
      }
    }
    else if (a == "--background-qp")
    {
      if (!(v = need_value(i))) return 2;
      cfg.encode.background_qp_delta = std::stoi(*v);
      cfg.encode.has_background_qp_delta = true;
    }
    else if (a == "--classes")
    {
      if (!(v = need_value(i))) return 2;
      if (!parse_classes(*v, cfg.classes)) return 2;
    }
    else if (a == "--qp")
    {
      if (!(v = need_value(i))) return 2;
      const auto eq = v->find('=');
      if (eq == std::string::npos)
      {
        std::fprintf(stderr, "--qp wants KIND=DELTA, got '%s'\n", v->c_str());
        return 2;
      }
      qp_overrides.emplace_back(v->substr(0, eq), std::stoi(v->substr(eq + 1)));
    }
    else if (a == "--margin-px")
    {
      if (!(v = need_value(i))) return 2;
      cfg.encode.margin_px = std::stoi(*v);
      cfg.encode.has_margin_px = true;
    }
    else if (a == "--min-roi-side")
    {
      if (!(v = need_value(i))) return 2;
      cfg.encode.min_roi_side = std::stoi(*v);
      cfg.encode.has_min_roi_side = true;
    }
    else if (a == "--max-qp-delta-per-frame")
    {
      if (!(v = need_value(i))) return 2;
      cfg.encode.max_qp_delta_per_frame = std::stoi(*v);
      cfg.encode.has_max_qp_delta_per_frame = true;
    }
    else if (a == "--target-bitrate")
    {
      if (!(v = need_value(i))) return 2;
      cfg.encode.target_bitrate = static_cast<uint64_t>(std::stoull(*v));
    }
    else if (a == "--bitrate-overshoot")
    {
      if (!(v = need_value(i))) return 2;
      cfg.encode.max_average_overshoot = std::stof(*v);
    }
    else if (a == "--help" || a == "-h") { print_roi_usage(); return 0; }
    else
    {
      std::fprintf(stderr, "unknown option '%s'\n", a.c_str());
      print_roi_usage();
      return 2;
    }
  }

  if (cfg.input_path.empty() || (cfg.encode.target.empty() && !cfg.detect_only))
  {
    print_roi_usage();
    return 2;
  }
  if (cfg.detect_only)
  {
    // Both of these would be a pass that produces nothing: the sidecar is the only output this
    // mode has, and mask/qp_map are painted on the way to the encoder that is not there.
    if (boxes_path == "-")
    {
      std::fprintf(stderr, "--detect-only writes the sidecar; --boxes - leaves no output\n");
      return 2;
    }
    if (cfg.regions != roi_region_form::boxes)
    {
      std::fprintf(stderr, "--detect-only supports --regions boxes only\n");
      return 2;
    }
  }
  if (cfg.classes.empty())
  {
    cfg.classes = { detection_kind::person, detection_kind::face,
      detection_kind::vehicle, detection_kind::license_plate };
  }

  cfg.input_path = absolute_path(cfg.input_path);
  // Named only when something will be written there. In --detect-only the default would put a
  // path to a file that is never created into the sidecar's "output" field.
  if (!cfg.detect_only)
  {
    cfg.encode.output_path = absolute_path(
      out_path.empty() ? default_sibling(cfg.input_path, ".roi.mp4") : out_path);
  }
  if (boxes_path != "-")
  {
    cfg.boxes_json_path = absolute_path(
      boxes_path.empty() ? default_sibling(cfg.input_path, ".boxes.json") : boxes_path);
  }
  if (cfg.regions == roi_region_form::qp_map && qpmap_path != "-")
  {
    cfg.qpmap_json_path = absolute_path(
      qpmap_path.empty() ? default_sibling(cfg.input_path, ".qpmap.json") : qpmap_path);
  }

  for (auto& [kind, delta] : qp_overrides)
    cfg.encode.kinds.push_back(roi_kind_quality{ kind, delta, pad });
  // Without per-kind rows the pad rides on RoiQuality.pad -- that is the importance path,
  // and it is what the archive pass uses. With per-kind rows each kind carries its own.
  if (pad > 0)
    cfg.encode.pad = pad;

  // Only what this mode actually uses. ANALYTICS_GRPC_PORT is deliberately not required: nothing
  // here listens, and demanding it would make an offline pass depend on a port it never binds.
  cfg.model_dir = require_env("ANALYTICS_MODEL_PATH");
  require_inference_device();
  cfg.reid_embed_interval_sec = require_env_int("ANALYTICS_REID_EMBED_INTERVAL_SEC", 1, 86400);

  return run_roi_file_job(cfg) ? 0 : 1;
}
}

int main(int argc, char** argv)
{
  // Before anything can open a demuxer: FFmpeg's own messages are worth keeping, so they go
  // through spdlog from here on rather than raw stderr -- with a repeat of the same message
  // collapsed to one line every few seconds.
  install_ffmpeg_log_bridge();

  const std::vector<std::string> args(argv + 1, argv + argc);
  for (const auto& a : args)
  {
    if (a == "--roi-file" || a == "--help" || a == "-h")
      return run_roi_cli(args);
  }

  const auto grpc_port = require_env("ANALYTICS_GRPC_PORT");
  const auto model_dir = require_env("ANALYTICS_MODEL_PATH");
  require_inference_device();
  // How often (seconds) a still-live track recomputes its re-id embedding. The vector itself rides
  // along with every detection of the track; this only bounds the inference.
  const int reid_embed_interval_sec = require_env_int("ANALYTICS_REID_EMBED_INTERVAL_SEC", 1, 86400);

  auto queue = std::make_shared<detection_queue>();

  auto watches = std::make_shared<watch_manager>(
    model_dir,
    reid_embed_interval_sec,
    [queue](const std::string& watch_id, uint64_t watch_generation,
      const final_detection& det)
    {
      queue->push(queued_detection{ watch_id, watch_generation, det });
    },
    open_decode_device());

  analytics_service_impl service(watches, queue, model_dir);

  // Offline passes over files, served beside the watches on the same port. Optional and bounded:
  // each pass loads its own models, so the default is one at a time.
  int max_file_jobs = 1;
  if (const char* v = std::getenv("ANALYTICS_MAX_FILE_JOBS"); v && *v)
    max_file_jobs = require_env_int("ANALYTICS_MAX_FILE_JOBS", 1, 64);
  frame_analysis_service_impl file_analysis(model_dir, reid_embed_interval_sec, max_file_jobs);

  const std::string grpc_bind = env_or("ANALYTICS_GRPC_BIND", "127.0.0.1");
  const std::string server_address = grpc_bind + ":" + grpc_port;
  grpc::ServerBuilder builder;
  builder.AddListeningPort(server_address, grpc::InsecureServerCredentials());
  builder.RegisterService(&service);
  builder.RegisterService(&file_analysis);
  // A decoded 4K frame is ~12 MB; the default send cap would refuse it.
  builder.SetMaxSendMessageSize(-1);

  auto server = builder.BuildAndStart();
  if (!server)
  {
    log()->critical("Failed to start gRPC server on {}", server_address);
    return 1;
  }

  log()->info("analytics-worker listening on {}", server_address);
  server->Wait();
  return 0;
}
