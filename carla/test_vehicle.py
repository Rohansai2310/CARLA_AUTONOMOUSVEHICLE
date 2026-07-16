from vehicle import VehicleManager

manager = VehicleManager()

manager.spawn_ego()

manager.spawn_traffic()

input("Press Enter to destroy actors...")

manager.destroy()