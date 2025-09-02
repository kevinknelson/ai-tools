# Import each tool so it self-registers with the registry via import side-effects and ignore the F401 warning
from .sales_by_year         import _run_sales_by_year           # noqa: F401
from .sales_by_month        import _run_sales_by_month          # noqa: F401
from .top_products          import _run_top_products            # noqa: F401
from .sales_by_region       import _run_sales_by_region         # noqa: F401
from .sales_by_demographics import _run_sales_by_demographics   # noqa: F401
