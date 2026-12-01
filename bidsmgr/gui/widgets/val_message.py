"""One validation message row used in the Editor's right pane.

Layout: ``[badge] [rule_label][body][fix button?]``. Body accepts rich
text (``Qt.TextFormat.RichText``) so the validator can highlight code
literals via ``<code>...</code>``. Lift-and-shift from
``inspector_proto/proto.py`` lines 463-483.

The ``ValMessage`` consumes the same shape that
:class:`bidsmgr.editor.types.Issue` produces (severity + rule_id +
message + optional fix label), so the editor view can bind to validator
output with no reshaping.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from .status_badge import StatusBadge

log = logging.getLogger(__name__)


class _Elided(QLabel):
    """A single-line label that shortens rather than setting a width floor.

    A plain QLabel reports its whole text as its MINIMUM width, so one long
    rule id or schema path stopped the whole validation pane from being
    narrowed. This one reports zero and elides to whatever it is given.
    """

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(text, parent)
        self._full = text
        self.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred,
        )

    def setText(self, text: str) -> None:  # noqa: N802 - Qt override
        self._full = text
        super().setText(text)
        self._elide()

    def minimumSizeHint(self):  # noqa: N802 - Qt override
        hint = super().minimumSizeHint()
        hint.setWidth(0)
        return hint

    def resizeEvent(self, event):  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        width = self.width()
        if width <= 0 or not self._full:
            return
        super().setText(
            self.fontMetrics().elidedText(
                self._full, Qt.TextElideMode.ElideMiddle, width,
            )
        )

    def full_text(self) -> str:
        return self._full


def _caption(text: str) -> QLabel:
    """The small uppercase word that says what the next line IS.

    The parts of a finding used to run together: a rule id, a message and a
    schema path stacked with nothing saying which was which. Naming them costs
    one quiet line each and makes the block scannable.
    """
    label = QLabel(text)
    label.setObjectName("val-caption")
    return label


_OBJECT_NAME_BY_SEVERITY: dict[str, str] = {
    "ok":   "val-msg-ok",
    "warn": "val-msg-warn",
    "err":  "val-msg-err",
}


class ValMessage(QFrame):
    """One validator finding rendered as a single row.

    ``severity`` ∈ {``"ok"``, ``"warn"``, ``"err"``}. Unknown severities
    fall back to the neutral ``val-msg`` object name (no tint).

    ``fix_label`` is optional — pass a string to render a small button
    next to the body, and connect to :pyattr:`fix_requested` to handle
    clicks. The widget never executes fixes itself (validator returns
    a fix label + opaque token; the controller decides how to apply).
    """

    # Emitted on fix-button click. Carries the issue's ``field`` (the
    # JSON key the finding refers to) so the host panel can focus that
    # row in the sidecar form; empty string when the issue has no
    # specific field.
    fix_requested = pyqtSignal(str)
    # Right-click on a WARNING: record that somebody looked at it and
    # decided to keep it. Never offered on an error: a tool that lets you
    # dismiss wrongness produces broken datasets quietly.
    accept_requested = pyqtSignal(str, str)   # (rule_id, field)
    # The "show me" button: open the evidence for this finding (the image
    # header for a header finding). Carries the rule id.
    view_requested = pyqtSignal(str)
    # The AI window has an answer for this finding. Hosts listing many
    # findings use it to repaint the row without rebuilding the list.
    ai_answered = pyqtSignal()

    def __init__(
        self,
        severity: str,
        rule: str,
        body_html: str,
        fix_label: Optional[str] = None,
        field: Optional[str] = None,
        schema_rule: Optional[str] = None,
        context: Optional[dict] = None,
        parent=None,
        view_label: Optional[str] = None,
        root: Any = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName(_OBJECT_NAME_BY_SEVERITY.get(severity, "val-msg"))

        self._severity = severity
        self._body_html = body_html
        self._fix_label = fix_label
        self._schema_rule = schema_rule or ""
        self._rule_id = rule or ""
        self._field_name = field or ""
        # What the host knows that this widget does not — which file the
        # finding is on, what kind of file that is — folded into the AI
        # agent's context by :meth:`_ask_ai`. Kept as data rather than a
        # signal so the button works wherever a ValMessage is used,
        # including inside dialogs that wire nothing up.
        self._context = dict(context or {})
        # The dataset that file belongs to, handed to :func:`ask` so the
        # explanation window can show the agent the dataset's shape and
        # read the file itself. Hosts that do not have one pass nothing
        # and the window sends neither.
        self._root = root
        # The visible "already asked" flag and the button it belongs to.
        # Both stay ``None`` when this row gets no AI controls.
        self._ai_btn: Optional[QPushButton] = None
        self._ai_flag: Optional[QLabel] = None
        self._ai_payload: Optional[dict] = None

        # Vertical, not horizontal. The old layout put the badge in a column
        # beside everything else and the field chip out on the right, which
        # set a width floor: the pane could not be squeezed narrower than
        # "badge + widest line + chip", and the chip collided with the rule
        # name long before that. Stacking means the only floor is the badge,
        # and every part is free to wrap.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(5)

        # A finding with no rule id, no field and no schema path is a plain
        # sentence: the scanner notes the Converter shows are exactly that.
        # Captioning a single sentence with "WHAT IS WRONG" adds a row and
        # says nothing, and the empty rule slot adds another. Those messages
        # get a one-line treatment instead.
        if not (rule or field or self._schema_rule):
            self._build_plain(outer, severity, body_html, fix_label)
            return

        # Line 1: what KIND of thing this is, and what it is about.
        head = QHBoxLayout()
        head.setSpacing(6)
        head.addWidget(StatusBadge(severity), 0, Qt.AlignmentFlag.AlignVCenter)
        rule_l = _Elided(rule)
        rule_l.setObjectName("val-rule")
        rule_l.setToolTip(rule)
        head.addWidget(rule_l, 1)
        if fix_label:
            btn = QPushButton(fix_label)
            btn.setObjectName("val-fix")
            btn.clicked.connect(
                lambda: self.fix_requested.emit(self._field_name)
            )
            head.addWidget(btn, 0, Qt.AlignmentFlag.AlignVCenter)
        if view_label:
            view = QPushButton(view_label)
            view.setObjectName("val-fix")
            view.setToolTip("Open the image with the evidence for this finding")
            view.clicked.connect(lambda: self.view_requested.emit(self._rule_id))
            head.addWidget(view, 0, Qt.AlignmentFlag.AlignVCenter)
        for control in self._ai_controls():
            head.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addLayout(head)

        # Line 2: WHICH field, on its own row rather than fighting the rule
        # name for the same line. Labelled, because a bare word in a chip
        # does not say what it is a chip of.
        if field:
            field_row = QHBoxLayout()
            field_row.setSpacing(6)
            field_row.addWidget(_caption("Field"))
            chip = QLabel(field)
            chip.setObjectName("val-field")
            chip.setToolTip("The metadata field this finding is about.")
            # A plain label with a Maximum policy: it hugs its text and can be
            # squeezed, but is never given zero width. ``_Elided`` here took
            # an Ignored policy and a maximum width, and between them the chip
            # collapsed to nothing: the caption showed and the field name did
            # not.
            chip.setSizePolicy(
                QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred,
            )
            field_row.addWidget(chip, 0)
            field_row.addStretch(1)
            outer.addLayout(field_row)

        # Line 3: what the validator actually said.
        outer.addWidget(_caption("What is wrong"))
        body_l = QLabel(body_html)
        body_l.setObjectName("val-body")
        body_l.setWordWrap(True)
        body_l.setTextFormat(Qt.TextFormat.RichText)
        body_l.setMinimumWidth(0)
        outer.addWidget(body_l)

        # Line 4: what the rule is FOR. The id lets a user CHECK the claim;
        # this says why the claim matters, which the codes never do.
        from ...editor.rule_help import explain as _explain_rule

        help_text = _explain_rule(rule)
        if help_text:
            meaning, action = help_text
            outer.addWidget(_caption("Why it matters"))
            note = QLabel(meaning + " " + action)
            note.setObjectName("val-explanation")
            note.setWordWrap(True)
            note.setMinimumWidth(0)
            note.setToolTip(meaning + "\n\n" + action)
            outer.addWidget(note)

        # Line 5: where the standard says it, when there is a schema rule
        # behind it. Findings BIDS Manager raises itself have none, and show
        # none rather than an invented provenance.
        if self._schema_rule:
            outer.addWidget(_caption("Defined in"))
            prov = _Elided(self._schema_rule)
            prov.setObjectName("val-provenance")
            prov.setToolTip(
                "Where this comes from in the BIDS schema.\n"
                "Look it up in the specification to see what the standard says."
            )
            outer.addWidget(prov)

        if str(severity).lower().startswith("warn"):
            self.setContextMenuPolicy(
                Qt.ContextMenuPolicy.CustomContextMenu
            )
            self.customContextMenuRequested.connect(self._on_context_menu)


    def _build_plain(
        self,
        outer: QVBoxLayout,
        severity: str,
        body_html: str,
        fix_label: Optional[str],
    ) -> None:
        """Badge and sentence on one line, for findings with no structure.

        No caption, no rule row, no provenance: there is nothing to tell
        apart. Tighter margins too, because these stack several-per-card in
        the Converter's chip dialogs and the padding was most of the height.

        No accept-this-warning menu either. An acceptance is recorded against
        a rule id, and these have none.
        """
        outer.setContentsMargins(8, 6, 8, 6)
        outer.setSpacing(4)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(
            StatusBadge(severity), 0, Qt.AlignmentFlag.AlignTop,
        )
        body = QLabel(body_html)
        body.setObjectName("val-body")
        body.setWordWrap(True)
        body.setTextFormat(Qt.TextFormat.RichText)
        body.setMinimumWidth(0)
        row.addWidget(body, 1)
        if fix_label:
            btn = QPushButton(fix_label)
            btn.setObjectName("val-fix")
            btn.clicked.connect(
                lambda: self.fix_requested.emit(self._field_name)
            )
            row.addWidget(btn, 0, Qt.AlignmentFlag.AlignTop)
        for control in self._ai_controls():
            row.addWidget(control, 0, Qt.AlignmentFlag.AlignTop)
        outer.addLayout(row)

    # ------------------------------------------------------------------
    # AI agent
    # ------------------------------------------------------------------

    def _ai_controls(self) -> list[Any]:
        """The "Ask AI" button and its answered flag, or nothing.

        Two reasons to withhold them. A clean file ("Entity set is
        valid.") gets no button: one that explains why nothing is wrong
        is a button nobody presses, and it makes the row read as if it
        had a problem. And Settings can turn the feature off - which also
        stops BIDS-Manager starting the agent at all, so the button never
        dangles in front of somebody who did not ask for it.

        The flag is drawn from the conversation store, not from what
        happened in this widget's lifetime, so a validation pane rebuilt
        after a rescan still shows which findings have an explanation to
        reopen.
        """
        if str(self._severity).lower() in ("ok", "info"):
            return []
        try:
            from ..ai_explainer import ai_enabled, build_payload, has_answer
        except Exception:                                # pragma: no cover
            log.debug("AI explainer unavailable", exc_info=True)
            return []
        if not ai_enabled():
            return []

        self._ai_payload = self._finding_payload(build_payload)
        answered = has_answer(self._ai_payload)

        btn = QPushButton("Ask AI")
        btn.setObjectName("val-ai")
        btn.setToolTip(self._ask_tooltip(answered))
        btn.clicked.connect(self._ask_ai)
        self._ai_btn = btn

        flag = QLabel("\u2713 Asked")
        flag.setObjectName("val-ai-asked")
        flag.setToolTip(
            "The AI has already explained this finding.\n\n"
            "The conversation is saved for as long as BIDS-Manager is "
            "open. Press Ask AI to read it again or ask a follow-up."
        )
        flag.setVisible(answered)
        self._ai_flag = flag
        return [btn, flag]

    @staticmethod
    def _ask_tooltip(answered: bool) -> str:
        if answered:
            return (
                "Open the saved AI conversation about this finding\n\n"
                "An explanation has already been generated. Reopening it "
                "does not send the finding to the model again; you can "
                "read the answer or ask a follow-up."
            )
        return (
            "Ask the BIDS AI agent\n\n"
            "Sends this finding to the AI agent in bidsmgr/ai_agent and "
            "asks for a plain-language explanation: what is wrong, why, "
            "and how to fix it.\n\n"
            "BIDS-Manager starts that agent for you when it opens, so "
            "there is nothing to run by hand. If it is still starting - "
            "the first answer loads a local model - the window waits; "
            "if it could not start, the window says why and points at "
            "Settings → AI Agent, where you can start it yourself."
        )

    def _finding_payload(self, build_payload) -> dict:
        return build_payload(
            severity=str(self._severity),
            message=self._body_html,
            rule_id=self._rule_id,
            field=self._field_name or None,
            fix_label=self._fix_label,
            extra=self._context,
        )

    def _ask_ai(self) -> None:
        """Hand this finding over and open the explanation window."""
        # Deferred: ``ai_explainer`` pulls in the dialog chrome and the
        # spinner, and neither belongs in the import path of every row
        # the pane renders before anybody has clicked anything.
        from ..ai_explainer import ask, build_payload

        payload = self._ai_payload or self._finding_payload(build_payload)
        dialog = ask(
            payload,
            parent=self.window(),
            # Without this the window cannot find the dataset to
            # describe or the file to read: ``context["path"]`` is
            # relative to the root by design, and only the host pane
            # knows what it is relative to.
            root=self._root,
        )
        if dialog is not None:
            dialog.answered.connect(self._on_ai_answered)

    def _on_ai_answered(self, _result: dict) -> None:
        """Put the flag up as soon as the first answer is in the store."""
        self._mark_asked()
        self.ai_answered.emit()

    def _mark_asked(self) -> None:
        if self._ai_flag is not None:
            self._ai_flag.setVisible(True)
        if self._ai_btn is not None:
            self._ai_btn.setToolTip(self._ask_tooltip(answered=True))

    def _on_context_menu(self, pos) -> None:
        from PyQt6.QtWidgets import QMenu

        from ..combo_popup import round_menu

        menu = QMenu(self)
        from ..combo_popup import delete_when_hidden
        delete_when_hidden(menu)  # built for this right-click only
        round_menu(menu)
        act = menu.addAction("Accept this warning...")
        act.setToolTip(
            "Record that you looked at this and decided it is fine, with a "
            "note saying why. Stored in the dataset, so the next reviewer "
            "sees it too."
        )
        if menu.exec(self.mapToGlobal(pos)) is act:
            self.accept_requested.emit(self._rule_id, self._field_name)


__all__ = ["ValMessage"]
