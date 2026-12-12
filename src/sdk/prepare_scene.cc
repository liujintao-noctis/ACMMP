#include "acmmp/view_selection.h"
#include "core/reconstruction_internal.h"
#include "sdk/status_boundary.h"

namespace acmmp {
Status PrepareScene(const SparseScene& input, const SelectionOptions& options, Scene& output,
                    SelectionReport& report) {
  output = {};
  report = {};
  return detail::InvokeSdk("selection",
                           [&] { detail::SelectViews(input, options, output, report); });
}
}  // namespace acmmp
