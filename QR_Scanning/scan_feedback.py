"""Nonblocking display notifications. Only the main thread renders OpenCV UI."""
import math
import queue
import time

import cv2
import numpy as np


def wrap_text(value, width, scale, thickness=1):
    # HighGUI's built-in font is ASCII; retain readable escapes for unsupported
    # characters rather than silently replacing content. JSONL preserves Unicode.
    value = ' '.join(str(value).split()).encode('ascii', 'backslashreplace').decode('ascii')
    lines, line = [], ''
    for word in value.split(' '):
        chunks = [word]
        while chunks:
            chunk = chunks.pop(0)
            proposed = (line+' '+chunk).strip()
            if cv2.getTextSize(proposed, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] <= width:
                line = proposed
                continue
            if line:
                lines.append(line)
                line = ''
                chunks.insert(0, chunk)
                continue
            # Also wrap long URLs/unbroken payloads without drawing outside the panel.
            end = max(1, len(chunk)//2)
            while end > 1 and cv2.getTextSize(chunk[:end], cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] > width:
                end //= 2
            lines.append(chunk[:end])
            if chunk[end:]:
                chunks.insert(0, chunk[end:])
    if line:
        lines.append(line)
    return lines or ['']


class ScanFeedback:
    def __init__(self, duration=5.):
        self.events = queue.Queue(64)
        self.duration = duration
        self.payload = None
        self.content = None
        self.status = 'waiting'
        self.error = None
        self.banner_until = 0.
        self.changed_at = 0.
        self.last_capture = float('-inf')
        self.lines_key = None
        self.lines = []

    def publish(self, event):
        """Called by the output worker; disk results remain authoritative."""
        try:
            self.events.put_nowait(dict(event))
        except queue.Full:
            try:
                self.events.get_nowait()
            except queue.Empty:
                pass
            try:
                self.events.put_nowait(dict(event))
            except queue.Full:
                pass

    def update(self, now=None):
        now = time.monotonic() if now is None else now
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            payload = event['original_payload']
            if event['type'] == 'decoded':
                stamp = event.get('capture_monotonic', now)
                if stamp < self.last_capture:
                    continue
                self.last_capture = stamp
                if payload != self.payload:
                    self.payload, self.content, self.error = payload, None, None
                    self.status = event['status']
                    self.changed_at = now
                self.banner_until = now+self.duration
            elif event['type'] == 'result' and payload == self.payload:
                status = event['status']
                content = event.get('content')
                if (status, content, event.get('error')) != (self.status, self.content, self.error):
                    self.changed_at = now
                self.status, self.content, self.error = status, content, event.get('error')
                # Content completion deserves a fresh visible acknowledgement, once.
                if status == 'ok':
                    self.banner_until = max(self.banner_until, now+self.duration)

    def render(self, image, now=None, stats=None):
        now = time.monotonic() if now is None else now
        self.update(now)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        scale = min(1., 1280/image.shape[1])
        view = cv2.resize(image, (max(320, round(image.shape[1]*scale)),
                                  max(180, round(image.shape[0]*scale))))
        height, width = view.shape[:2]
        footer_height = 174
        canvas = np.full((height+footer_height, width, 3), (25, 20, 17), np.uint8)
        canvas[:height] = view
        green = (70, 245, 70)
        active = now < self.banner_until
        if active:
            border = 8 if int(now*2) % 2 else 13
            cv2.rectangle(canvas, (0, 0), (width-1, height-1), green, border)
            bw, bh = min(410, width-32), 112
            x, y = width-bw-16, 16
            cv2.rectangle(canvas, (x-3, y-3), (width-13, y+bh+3), (255,255,255), -1)
            cv2.rectangle(canvas, (x, y), (width-16, y+bh), green, -1)
            size = min(1.75, (bw-24)/155)
            cv2.putText(canvas, 'SCANNED', (x+14, y+53), cv2.FONT_HERSHEY_SIMPLEX, size, (12,40,12), 3, cv2.LINE_AA)
            detail = 'Fetching page content...' if self.status == 'resolving' else 'Content ready' if self.status == 'ok' else 'QR decoded - see result below'
            cv2.putText(canvas, detail, (x+14, y+88), cv2.FONT_HERSHEY_SIMPLEX, .5, (12,40,12), 1, cv2.LINE_AA)
        color = green if self.status == 'ok' else (70,190,255) if self.status in ('resolving','resolution_failed') else (190,190,190)
        title = {'waiting':'READY TO SCAN', 'resolving':'QR SCANNED | FETCHING CONTENT',
                 'ok':'QR SCANNED | CONTENT', 'resolution_failed':'QR SCANNED | CONTENT UNAVAILABLE',
                 'decoded_only':'QR PAYLOAD | LINK LOOKUP DISABLED'}.get(self.status, 'QR RESULT')
        text = self.content if self.content is not None else self.error if self.error else (
            'Fetching the page text. Camera scanning continues.' if self.status == 'resolving'
            else 'Hold the QR in view. The last result will stay here.')
        cv2.line(canvas, (0,height), (width,height), color, 3)
        cv2.putText(canvas, title, (16,height+28), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
        text_scale = 1.55 if self.content is not None and len(str(text)) <= 36 and width >= 700 else .72
        key = (text, width, text_scale)
        if key != self.lines_key:
            self.lines = wrap_text(text, width-32, text_scale)
            self.lines_key = key
        per_page = 2 if text_scale > 1 else 3
        pages = max(1, math.ceil(len(self.lines)/per_page))
        page = int(max(0, now-self.changed_at)//6) % pages
        for i, line in enumerate(self.lines[page*per_page:(page+1)*per_page]):
            cv2.putText(canvas, line, (16,height+68+i*(44 if text_scale > 1 else 29)),
                        cv2.FONT_HERSHEY_SIMPLEX, text_scale, (245,245,245), 2 if text_scale>1 else 1, cv2.LINE_AA)
        info = f'Content page {page+1}/{pages} | ' if pages > 1 else ''
        if stats and width >= 760:
            info += f'Camera {stats.get("delivered_fps",0):.1f} FPS | decode {stats.get("decode_ms",0):.0f} ms | '
        if width < 500:
            info = ''
        info += 'Q / Esc: quit'
        cv2.putText(canvas, info, (16,height+157), cv2.FONT_HERSHEY_SIMPLEX, .48, (170,180,180), 1, cv2.LINE_AA)
        return canvas
