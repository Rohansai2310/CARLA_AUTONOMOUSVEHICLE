import carla


class GPSManager:

    def __init__(self, vehicle):

        self.vehicle = vehicle

    def get_location(self):

        return self.vehicle.get_location()