from __future__ import annotations

from contextlib import contextmanager
from html import escape
from io import BytesIO
from typing import Iterator, Literal

import streamlit as st


def metric_card(
    label: str,
    value: str | int | float,
    *,
    delta: str | int | float | None = None,
    tooltip: str | None = None,
) -> None:
    with st.container(border=True):
        st.metric(
            label,
            value,
            delta=delta,
            help=tooltip,
            width="stretch",
        )


def section_header(
    title: str,
    subtitle: str | None = None,
    *,
    level: Literal["title", "header", "subheader"] = "subheader",
    icon: str | None = None,
) -> None:
    heading = getattr(st, level)
    options = {"icon": icon} if icon else {}
    heading(title, **options)
    if subtitle:
        st.caption(subtitle)


def callout(
    message: str,
    *,
    kind: Literal["info", "success", "warning", "error"] = "info",
    title: str | None = None,
) -> None:
    renderer = {
        "info": st.info,
        "success": st.success,
        "warning": st.warning,
        "error": st.error,
    }[kind]
    renderer(message, title=title)


def render_empty_state(
    title: str,
    guidance: str,
    *,
    icon: str = "image_search",
) -> None:
    with st.container(border=True):
        st.markdown(f"#### :material/{icon}: {escape(title)}")
        st.caption(guidance)


@contextmanager
def loading_state(label: str) -> Iterator[None]:
    with st.skeleton(height=120):
        st.caption(label)
        yield


def render_chart_card(
    title: str,
    figure,
    *,
    caption: str,
    csv_data: str | bytes,
    filename: str,
) -> None:
    image_buffer = BytesIO()
    figure.savefig(
        image_buffer,
        format="png",
        dpi=300,
        bbox_inches="tight",
        facecolor=figure.get_facecolor(),
    )
    image_buffer.seek(0)
    csv_bytes = csv_data.encode("utf-8") if isinstance(csv_data, str) else csv_data

    with st.container(border=True):
        st.subheader(title)
        st.caption(caption)
        st.pyplot(figure, width="stretch", alt=title)
        with st.container(horizontal=True):
            st.download_button(
                "Download PNG",
                data=image_buffer.getvalue(),
                file_name=f"{filename}.png",
                mime="image/png",
                width="content",
            )
            st.download_button(
                "Download CSV",
                data=csv_bytes,
                file_name=f"{filename}.csv",
                mime="text/csv",
                width="content",
            )


def render_status_badges(
    statuses: tuple[tuple[str, bool], ...],
) -> None:
    with st.container(horizontal=True):
        for label, ready in statuses:
            st.badge(
                f"{label} · {'ready' if ready else 'unavailable'}",
                icon=":material/check_circle:" if ready else ":material/warning:",
                color="green" if ready else "orange",
            )


def render_footer(*, version: str, last_evaluated: str) -> None:
    st.markdown(
        "<div class='marine-footer'>"
        f"MarineScanAI · Version {escape(version)} · "
        f"Last evaluated {escape(last_evaluated)} · Human review remains essential."
        "</div>",
        unsafe_allow_html=True,
    )
