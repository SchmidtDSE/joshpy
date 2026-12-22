"""inspect-exports against the real Josh jar: custom tags fill in export paths."""

from __future__ import annotations

from textwrap import dedent

import pytest

from joshpy.cli import InspectExportsConfig

pytestmark = pytest.mark.integration

TAGGED_MODEL = dedent("""\
    start simulation Main
      grid.size = 1 count
      grid.low = 0 count latitude, 0 count longitude
      grid.high = 2 count latitude, 2 count longitude
      steps.low = 0 count
      steps.high = 1 count
      exportFiles.patch = "{prefix}/rep_{replicate}.csv"
    end simulation

    start patch Default
      export.value.step = 1
    end patch
""")


def test_tag_supplies_scheme_and_host(josh_cli, tmp_path):
    """A tag at the start of the path can supply the scheme, as it can in a run."""
    script = tmp_path / "tagged.josh"
    script.write_text(TAGGED_MODEL)

    paths = josh_cli.inspect_exports(
        InspectExportsConfig(
            script=script,
            simulation="Main",
            custom_tags={"prefix": "minio://bucket/ns/run_hash=abc"},
        )
    )

    patch = paths.export_files["patch"]
    assert patch is not None
    assert patch.raw == "minio://bucket/ns/run_hash=abc/rep_{replicate}.csv"
    assert patch.protocol == "minio"
    assert patch.host == "bucket"
    assert patch.path == "/ns/run_hash=abc/rep_{replicate}.csv"
