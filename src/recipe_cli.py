"""Process one prepared manifest in a fresh interpreter with the chosen Data-Juicer recipe."""

from functools import partial

from data_juicer.core.data.dj_dataset import NestedDataset
from data_juicer.ops.filter.specified_numeric_field_filter import SpecifiedNumericFieldFilter

from dispatch import PipeDispatcher
from execute import parser, run


def upstream_select(rows, predicate, *, monitor=True):
    """Use the upstream numeric Filter on a projected table; forward the original records."""
    if not rows:
        return []
    limits = {}
    if predicate.relation in ("ge", "eq"):
        limits["min_value"] = predicate.value
    if predicate.relation in ("le", "eq"):
        limits["max_value"] = predicate.value
    op = SpecifiedNumericFieldFilter(field_key=predicate.field, num_proc=1, skip_op_error=False, **limits)
    projection = [{"row_index": i, predicate.field: row[predicate.field]} for i, row in enumerate(rows)]
    selected = NestedDataset.from_list(projection).process([op], open_monitor=monitor)
    return [rows[i] for i in selected["row_index"]]


if __name__ == "__main__":
    command = parser()
    command.set_defaults(verify_inputs=True)
    command.add_argument("--dispatch-policy", choices=("contiguous", "lpt", "fifo", "cost"),
                         help="Use the matched pipe executor instead of the Data-Juicer local Mapper executor.")
    command.add_argument("--manual-dj-filter", action="store_true",
                         help="Explicitly run the Data-Juicer numeric Filter before the Mapper.")
    command.add_argument("--no-dj-monitor", dest="dj_monitor", action="store_false",
                         help="Disable Data-Juicer resource monitoring for both the Filter and the Mapper.")
    options = command.parse_args()
    if options.manual_dj_filter and not (options.predicate and options.pushdown):
        command.error("The manually ordered filter needs a predicate and --pushdown")
    dispatcher = None
    if options.dispatch_policy:
        dispatcher = PipeDispatcher(options.dispatch_policy, options.workers, options.output / "timeline.json")
    selector = partial(upstream_select, monitor=options.dj_monitor) if options.manual_dj_filter else None
    run(options, dispatcher=dispatcher, source_selector=selector)
