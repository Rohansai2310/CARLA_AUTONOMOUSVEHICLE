import carla


class IMUManager:

    def __init__(self, vehicle):

        self.vehicle = vehicle

    def get_rotation(self):

        return self.vehicle.get_transform().rotation

    def get_velocity(self):

        return self.vehicle.get_velocity()