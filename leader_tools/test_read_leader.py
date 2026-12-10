import contextlib
import io
import unittest
from unittest.mock import Mock, patch
from read_leader import Reader, signed, reference


def sample(t=0):
    return dict(monotonic_s=t, motors=[dict(id=i, torque=0, error=0,
        position=2048, voltage_v=11.8, temperature_c=25) for i in range(1, 8)])


class CommissioningTests(unittest.TestCase):
    def test_open_error_is_not_hidden_by_cleanup(self):
        with patch('dynamixel_sdk.PortHandler') as factory:
            port = factory.return_value
            port.ser = None
            port.openPort.side_effect = OSError('Resource busy')
            with self.assertRaisesRegex(OSError, 'Resource busy'):
                Reader('/unused', 1000000)
            port.closePort.assert_not_called()

    def test_negative_and_multiturn_position(self):
        self.assertEqual(signed(0xffffffff, 32), -1)
        self.assertEqual(signed(0x80000000, 32), -2147483648)
        self.assertEqual(signed(8192, 32), 8192)

    def test_hardware_alert_does_not_block_but_failed_read_does(self):
        reader = Reader.__new__(Reader)
        reader.packet = Mock()
        reader.check(0, 0x80, 3)
        with self.assertRaises(RuntimeError):
            reader.check(-3001, 0, 3)
        with self.assertRaises(RuntimeError):
            reader.check(0, 0x84, 3)

    def test_raw_health_values_are_returned_without_filtering(self):
        with patch('dynamixel_sdk.PortHandler'), patch('dynamixel_sdk.GroupSyncRead'):
            reader = Reader('/unused', 1000000)
        reader.group.txRxPacket.return_value = 0
        reader.group.isAvailable.return_value = True
        values = {64: 1, 70: 4, 132: 9000, 144: 122, 146: 65}
        reader.group.getData.side_effect = lambda motor, addr, size: values[addr]
        result = reader.sample()
        self.assertEqual(len(result['motors']), 7)
        self.assertEqual(result['motors'][2], dict(id=3, torque=1, error=4,
                         position=9000, voltage_v=12.2, temperature_c=65))
        reader.group.isAvailable.return_value = False
        with self.assertRaisesRegex(RuntimeError, 'Missing fresh data'):
            reader.sample()

    def test_fast_sampling_reads_only_fresh_signed_positions(self):
        with patch('dynamixel_sdk.PortHandler'), patch('dynamixel_sdk.GroupSyncRead') as group:
            reader = Reader('/unused', 1000000, positions_only=True)
        group.assert_called_once_with(reader.port, reader.packet, 132, 4)
        reader.group.txRxPacket.return_value = 0
        reader.group.getData.return_value = 0xffffffff
        self.assertEqual(reader.sample()['motors'], [dict(id=i, position=-1) for i in range(1, 8)])
        self.assertEqual(reader.group.getData.call_count, 7)

    def make_reader(self, results, device='/unused'):
        with patch('dynamixel_sdk.PortHandler'), patch('dynamixel_sdk.GroupSyncRead') as group, \
             patch.object(Reader, '_set_receive_latency'), patch('read_leader.sys.platform', 'darwin'), \
             patch('read_leader.time.sleep'):
            group.return_value.txRxPacket.side_effect = results
            group.return_value.getData.return_value = 5
            return Reader(device, 1000000, positions_only=True)

    def test_sdk_result_codes_match(self):
        import dynamixel_sdk
        import read_leader
        self.assertEqual((read_leader.COMM_RX_TIMEOUT, read_leader.COMM_RX_CORRUPT),
                         (dynamixel_sdk.COMM_RX_TIMEOUT, dynamixel_sdk.COMM_RX_CORRUPT))

    def test_startup_drains_late_replies_and_needs_consecutive_fresh_samples(self):
        reader = self.make_reader([-3001, -3001, 0, -3002, 0, 0], '/dev/cu.usbserial-FTAAMPJG')
        self.assertEqual(reader.group.txRxPacket.call_count, 6)
        self.assertEqual(reader.port.clearPort.call_count, 6)

    def test_lost_or_damaged_reply_is_retried_after_draining(self):
        for code in (-3001, -3002):
            with self.subTest(code=code), patch('read_leader.time.sleep') as sleep:
                reader = self.make_reader([code, code, 0])
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(len(reader.sample()['motors']), 7)
                self.assertEqual(reader.port.clearPort.call_count, 2)
                self.assertEqual(sleep.call_count, 2)

    def test_persistent_or_other_read_failures_still_stop(self):
        for results, calls in (([-3001]*9, 3), ([-3002]*9, 3), ([-1000]*9, 1)):
            with self.subTest(results=results[0]), patch('read_leader.time.sleep'):
                reader = self.make_reader(results)
                reader.packet.getTxRxResult = Mock(return_value='failed')
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'failed'):
                    reader.sample()
                self.assertEqual(reader.group.txRxPacket.call_count, calls)

    def test_capture_does_not_invent_calibration(self):
        data = reference([sample(i/10) for i in range(10)], [])
        self.assertFalse(data['calibrated'])
        self.assertIsNone(data['signs'])
        self.assertIsNone(data['reference_joint_rad'])
        self.assertEqual(data['reference_counts'], [2048]*7)

    def test_motion_and_short_capture_rejected(self):
        window = [sample(i/10) for i in range(10)]
        window[-1]['motors'][4]['position'] += 13
        with self.assertRaises(RuntimeError):
            reference(window, [])
        with self.assertRaises(RuntimeError):
            reference([sample(0), sample(.1)], [])


if __name__ == '__main__':
    unittest.main()
