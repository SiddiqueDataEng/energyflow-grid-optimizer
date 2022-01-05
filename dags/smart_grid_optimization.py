"""
EnergyFlow Grid Optimizer - Smart Grid Optimization DAG
Smart grid data pipeline with demand forecasting and renewable energy integration
"""

import os
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.models import Variable
from airflow.utils.task_group import TaskGroup

# Import custom modules
import sys
sys.path.append('/opt/airflow/scripts')
from data_collectors.smart_meter_collector import SmartMeterCollector
from data_collectors.weather_data_collector import WeatherDataCollector
from data_collectors.grid_sensor_collector import GridSensorCollector
from data_collectors.market_price_collector import MarketPriceCollector
from data_collectors.renewable_energy_collector import RenewableEnergyCollector
from utils.clickhouse_client import ClickHouseClient
from utils.mqtt_client import MQTTClient
from ml_models.demand_forecaster im