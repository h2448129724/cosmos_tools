"""Independent loopback-only Modbus peer for integration and failure testing."""

from __future__ import annotations

import socket
import struct
from threading import Event, Thread


class Peer:
    def __init__(self):
        self.server = socket.socket()
        self.server.bind(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.server.listen(3)
        self.server.settimeout(0.1)
        self.stop = Event()
        self.thread = Thread(target=self.run, daemon=True)
        self.requests = []
        self.registers = {10: 0x1234, 11: 0x89AB, 110: 12}
        self.coils = {7: 1, 10: 1}
        self.transform = lambda adu: adu
        self.fragment = False
        self.connections = 0

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.server.close()
        self.thread.join(2)
        assert not self.thread.is_alive()

    def run(self):
        while not self.stop.is_set():
            try:
                client, _ = self.server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self.connections += 1
            try:
                with client, client.makefile("rb") as stream:
                    client.settimeout(1)
                    while not self.stop.is_set():
                        header = stream.read(6)
                        if len(header) != 6:
                            break
                        n = int.from_bytes(header[4:], "big")
                        request = stream.read(n)
                        if len(request) != n:
                            break
                        self.requests.append(request)
                        body = request[:1] + self.handle(request[1:])
                        packet = self.transform(header[:4] + len(body).to_bytes(2, "big") + body)
                        if packet is None:
                            break
                        if self.fragment:
                            for byte in packet:
                                client.sendall(bytes([byte]))
                        else:
                            client.sendall(packet)
            except OSError:
                pass

    def handle(self, pdu):
        fc, start, count = struct.unpack(">BHH", pdu[:5])
        if fc in (1, 2):
            bits = sum(self.coils.get(start + i, 0) << i for i in range(count))
            data = bits.to_bytes((count + 7) // 8, "little")
        elif fc in (3, 4):
            data = b"".join(self.registers.get(start + i, 0).to_bytes(2, "big") for i in range(count))
        elif fc == 5:
            self.coils[start] = int(count == 0xFF00)
            return pdu
        elif fc == 6:
            self.registers[start] = count
            return pdu
        elif fc == 16:
            for i in range(count):
                self.registers[start + i] = int.from_bytes(pdu[6 + i * 2 : 8 + i * 2], "big")
            return pdu[:5]
        else:
            return bytes([fc | 128, 1])
        return bytes([fc, len(data)]) + data
