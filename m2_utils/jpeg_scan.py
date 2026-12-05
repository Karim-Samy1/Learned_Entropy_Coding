"""M2: read the entropy-coded scan size of a baseline sequential JPEG."""

# Count the single baseline JPEG scan, including stuffing and restart bytes.
def entropy_scan_bytes(data: bytes) -> int:

    if not data.startswith(b"\xff\xd8"):
        raise ValueError("Not a JPEG file")
    position = 2
    baseline = False
    while position < len(data):
        if data[position] != 0xFF:
            raise ValueError("Invalid JPEG marker")
        while position < len(data) and data[position] == 0xFF:
            position += 1
        if position >= len(data):
            raise ValueError("Truncated JPEG marker")
        marker = data[position]
        position += 1
        if marker == 0xD9:
            break
        if marker in range(0xD0, 0xD9) or marker == 0x01:
            continue
        if position + 2 > len(data):
            raise ValueError("Truncated JPEG segment")
        # JPEG marker syntax: ITU-T T.81. Segment lengths include the two
        # length bytes, not the marker, so advancing by length skips the segment.
        length = int.from_bytes(data[position:position + 2], "big")
        if length < 2 or position + length > len(data):
            raise ValueError("Invalid JPEG segment length")
        # SOF0 identifies baseline sequential JPEG; other supported SOF types are rejected.
        if marker == 0xC0:
            baseline = True
        elif marker in (0xC1, 0xC2, 0xC3, 0xC9, 0xCA, 0xCB):
            raise ValueError("Only baseline sequential JPEG is supported")
        position += length
        if marker != 0xDA:
            continue
        if not baseline:
            raise ValueError("Expected baseline sequential JPEG")
        # The scan starts after SOS; stuffed bytes and restart markers belong to its size.
        start = position
        while position < len(data):
            if data[position] != 0xFF:
                position += 1
                continue
            marker_start = position
            while position < len(data) and data[position] == 0xFF:
                position += 1
            if position >= len(data):
                raise ValueError("Truncated JPEG scan")
            scan_marker = data[position]
            position += 1
            # FF 00 is a stuffed data byte; RST0..RST7 are in-scan restart markers.
            if scan_marker == 0 or 0xD0 <= scan_marker <= 0xD7:
                continue
            if scan_marker == 0xD9:
                # EOI is a container marker, not part of the entropy-coded scan.
                return marker_start - start
            raise ValueError("Multiple scans are not supported")
        raise ValueError("JPEG scan has no end marker")
    raise ValueError("JPEG has no scan")