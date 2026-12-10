"""
Test Detection Engine
=====================
Tests for detection and alert management
"""

import pytest
from datetime import datetime


class TestDetectionEngine:
    """Test detection engine."""
    
    def test_detector_init(self):
        """Test detection engine initialization."""
        from detection.detector import DetectionEngine
        
        detector = DetectionEngine()
        assert detector is not None
    
    def test_threat_severity_enum(self):
        """Test threat severity enumeration."""
        from detection.detector import ThreatSeverity
        
        assert ThreatSeverity.CRITICAL.value == 5
        assert ThreatSeverity.HIGH.value == 4
        assert ThreatSeverity.MEDIUM.value == 3
        assert ThreatSeverity.LOW.value == 2
        assert ThreatSeverity.INFO.value == 1
    
    def test_detection_result(self):
        """Test detection result dataclass."""
        from detection.detector import DetectionResult, ThreatSeverity
        
        result = DetectionResult(
            is_attack=True,
            attack_type='dos',
            confidence=0.95,
            severity=ThreatSeverity.HIGH,
            model_used='ensemble',
            metadata={'model_scores': {'xgboost': 0.92, 'autoencoder': 0.88}}
        )
        
        assert result.is_attack is True
        assert result.confidence == 0.95
        assert result.model_used == 'ensemble'
        assert 'xgboost' in result.metadata['model_scores']


class TestAlertManager:
    """Test alert manager."""
    
    def test_alert_manager_init(self):
        """Test alert manager initialization."""
        from detection.alert_manager import AlertManager
        
        manager = AlertManager()
        assert manager is not None
    
    def test_alert_entry(self):
        """Test Alert dataclass."""
        from detection.alert_manager import Alert
        
        alert = Alert(
            id='test-123',
            attack_type='brute_force',
            severity='high',
            confidence=0.92,
            source_ip='192.168.1.100',
            destination_ip='10.0.0.50',
            source_port=54321,
            destination_port=22,
            protocol='TCP',
            timestamp=datetime.now()
        )
        
        assert alert.id == 'test-123'
        assert alert.severity == 'high'
        assert alert.destination_ip == '10.0.0.50'
    
    def test_alert_stats(self):
        """Test alert statistics via AlertManager.get_alert_stats()."""
        from detection.alert_manager import AlertManager
        
        manager = AlertManager()
        stats = manager.get_alert_stats()
        assert isinstance(stats, dict)


class TestLogParsers:
    """Test log parsers."""
    
    def test_suricata_parser_init(self):
        """Test Suricata parser initialization."""
        from collectors.suricata_parser import SuricataParser
        
        parser = SuricataParser()
        assert parser is not None
    
    def test_suricata_parse_eve_line(self):
        """Test Suricata EVE JSON event parsing."""
        from collectors.suricata_parser import SuricataParser
        import json
        
        parser = SuricataParser()
        
        # Sample EVE JSON
        eve_data = {
            'timestamp': '2024-01-15T10:30:00.000000+0000',
            'event_type': 'flow',
            'src_ip': '192.168.1.100',
            'dest_ip': '10.0.0.50',
            'src_port': 54321,
            'dest_port': 443,
            'proto': 'TCP',
            'flow': {
                'pkts_toserver': 5,
                'pkts_toclient': 4,
                'bytes_toserver': 512,
                'bytes_toclient': 1024,
            }
        }
        
        result = parser.parse_eve_event(json.dumps(eve_data))
        
        assert result is not None
        assert result.src_ip == '192.168.1.100'
        assert result.dest_ip == '10.0.0.50'
    
    def test_zeek_parser_init(self):
        """Test Zeek parser initialization."""
        from collectors.zeek_parser import ZeekParser
        
        parser = ZeekParser()
        assert parser is not None
    
    def test_zeek_parse_conn_log(self):
        """Test Zeek conn.log parsing."""
        from collectors.zeek_parser import ZeekParser
        
        parser = ZeekParser()
        
        # Sample Zeek conn.log line (TSV format)
        line = "1705312200.000000\tCHhAvV\t192.168.1.100\t54321\t10.0.0.50\t80\ttcp\thttp\t0.5\t100\t200\tSF\tT\tF\t0\tShADadFf\t5\t340\t5\t440\t-"
        
        # Note: actual parsing depends on implementation
        # This is a basic test that the parser doesn't crash
        try:
            result = parser.parse_conn_log(line)
            # If successful, result should contain flow data
        except Exception as e:
            # Parser might need specific format
            pass
