"""
Phase 11 — Final Cut Pro X XML export.
Generates FCP X compatible FCPXML v1.11 from a list of ChunkNodes.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import List

from broll.memory.schemas import ChunkNode


def generate_fcpxml(
    chunks: List[ChunkNode],
    project_name: str = "BRoll Export",
    frame_rate: int = 25,
) -> str:
    """
    Generate FCPXML v1.11 string from chunks.
    Only include chunks where qa_passed=True and tier != "REJECT".
    Sort by edit_priority (None → last).

    Structure:
    <?xml version="1.0" encoding="UTF-8"?>
    <!DOCTYPE fcpxml>
    <fcpxml version="1.11">
      <resources>
        <format id="r1" frameDuration="1/{frame_rate}s" .../>
        <!-- one <asset> per chunk -->
      </resources>
      <library>
        <event name="{project_name}">
          <project name="{project_name}">
            <sequence ...>
              <spine>
                <!-- one <clip> per chunk, duration = tc_out - tc_in -->
              </spine>
            </sequence>
          </project>
        </event>
      </library>
    </fcpxml>

    Use stdlib xml.etree.ElementTree for generation.
    Each clip: id=chunk_id, name=chunk_id[:8], start="0s", duration="{duration}s"
    Use candidate_in/candidate_out if set, else tc_in/tc_out.
    Returns XML string (str).
    """
    # Filter: qa_passed=True and tier != "REJECT"
    filtered = [c for c in chunks if c.qa_passed and c.tier != "REJECT"]

    # Sort by edit_priority (None → last)
    filtered.sort(key=lambda c: (c.edit_priority is None, c.edit_priority))

    # Build XML tree
    root = ET.Element("fcpxml", version="1.11")

    # <resources>
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        frameDuration=f"1/{frame_rate}s",
        width="1920",
        height="1080",
        colorSpace="1-1-1 (Rec. 709)",
    )

    for chunk in filtered:
        tc_in = chunk.candidate_in if chunk.candidate_in is not None else chunk.tc_in
        tc_out = chunk.candidate_out if chunk.candidate_out is not None else chunk.tc_out
        duration = tc_out - tc_in
        ET.SubElement(
            resources,
            "asset",
            id=chunk.chunk_id,
            name=chunk.chunk_id[:8],
            duration=f"{duration}s",
            format="r1",
        )

    # <library> → <event> → <project> → <sequence> → <spine>
    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name=project_name)
    project = ET.SubElement(event, "project", name=project_name)
    sequence = ET.SubElement(
        project,
        "sequence",
        format="r1",
        tcStart="0s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate="48k",
    )
    spine = ET.SubElement(sequence, "spine")

    for chunk in filtered:
        tc_in = chunk.candidate_in if chunk.candidate_in is not None else chunk.tc_in
        tc_out = chunk.candidate_out if chunk.candidate_out is not None else chunk.tc_out
        duration = tc_out - tc_in
        ET.SubElement(
            spine,
            "clip",
            id=chunk.chunk_id,
            name=chunk.chunk_id[:8],
            start="0s",
            duration=f"{duration}s",
            ref=chunk.chunk_id,
        )

    xml_str = ET.tostring(root, encoding="unicode", xml_declaration=False)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n{xml_str}'


def validate_fcpxml(xml_str: str) -> bool:
    """
    Validate that xml_str is parseable XML with root tag 'fcpxml'.
    Returns True if valid, False otherwise.
    """
    try:
        # Strip XML declaration and DOCTYPE before parsing — stdlib ET does not
        # support DOCTYPE declarations and will raise ParseError on them.
        stripped = xml_str
        if stripped.startswith("<?xml"):
            # Remove everything up to and including the first "?>"
            idx = stripped.index("?>")
            stripped = stripped[idx + 2:].lstrip()
        if stripped.startswith("<!DOCTYPE"):
            # Remove the DOCTYPE line (ends at first ">")
            idx = stripped.index(">")
            stripped = stripped[idx + 1:].lstrip()
        root = ET.fromstring(stripped)
        return root.tag == "fcpxml"
    except (ET.ParseError, ValueError):
        return False
