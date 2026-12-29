#pragma once

#include <cstdlib>
#include <string>

#include <grpcpp/grpcpp.h>

// Dapr app-token check shared by the worker's gRPC services. When APP_API_TOKEN is set, every
// callback from the local Dapr sidecar must carry the same value in the "dapr-api-token"
// metadata; when it is unset (the development and legacy runs), the check is a no-op.
namespace dapr_auth {

inline std::string env_value(const char* key)
{
  const char* value = std::getenv(key);
  return value && *value ? std::string(value) : std::string();
}

inline bool constant_time_equal(const std::string& left, const std::string& right)
{
  if (left.size() != right.size()) return false;
  unsigned char diff = 0;
  for (std::size_t i = 0; i < left.size(); ++i)
    diff |= static_cast<unsigned char>(left[i] ^ right[i]);
  return diff == 0;
}

inline grpc::Status check_app_token(grpc::ServerContext* context)
{
  const std::string expected = env_value("APP_API_TOKEN");
  if (expected.empty()) return grpc::Status::OK;
  if (!context)
    return grpc::Status(grpc::StatusCode::UNAUTHENTICATED, "dapr-api-token is required");
  const auto metadata = context->client_metadata();
  const auto range = metadata.equal_range("dapr-api-token");
  for (auto it = range.first; it != range.second; ++it)
  {
    const std::string presented(it->second.data(), it->second.size());
    if (constant_time_equal(presented, expected)) return grpc::Status::OK;
  }
  return grpc::Status(grpc::StatusCode::UNAUTHENTICATED,
    "missing or invalid dapr-api-token");
}

} // namespace dapr_auth
