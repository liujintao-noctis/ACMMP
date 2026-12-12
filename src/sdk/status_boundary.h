#pragma once
#include <filesystem>
#include <ios>
#include <new>

#include "acmmp/acmmp_types.h"

namespace acmmp::detail {
template <typename F>
Status InvokeSdk(const char* stage, F fn) {
  try {
    fn();
    return {};
  } catch (const Status& s) {
    return s;
  } catch (const std::filesystem::filesystem_error& e) {
    return {Error::kIo, e.what(), "output"};
  } catch (const std::ios_base::failure& e) {
    return {Error::kIo, e.what(), "output"};
  } catch (const std::bad_alloc&) {
    return {Error::kResource, "host memory exhausted", stage};
  } catch (const std::exception& e) {
    return {Error::kInternal, e.what(), stage};
  } catch (...) {
    return {Error::kInternal, "unknown failure", stage};
  }
}
}  // namespace acmmp::detail
