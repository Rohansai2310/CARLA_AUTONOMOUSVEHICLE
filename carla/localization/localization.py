from localization.gps_manager import GPSManager
from localization.imu_manager import IMUManager


class Localization:

    def __init__(self, vehicle):

        self.gps = GPSManager(vehicle)

        self.imu = IMUManager(vehicle)

    def update(self):

        return {

            "location": self.gps.get_location(),

            "rotation": self.imu.get_rotation(),

            "velocity": self.imu.get_velocity(),

        }