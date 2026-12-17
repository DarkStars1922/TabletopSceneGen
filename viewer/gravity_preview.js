    let gravityWorld = null;
    let gravityItems = [];
    let gravityRunning = false;
    const gravityClock = new THREE.Clock();
    const dropButton = document.getElementById("btn-drop");
    const pauseButton = document.getElementById("btn-pause");
    const resetButton = document.getElementById("btn-reset-physics");

    function resetGravity() {
      gravityRunning = false;
      for (const item of gravityItems) {
        item.node.position.copy(item.position);
        item.node.quaternion.copy(item.quaternion);
        item.node.scale.copy(item.scale);
      }
      gravityItems = [];
      gravityWorld = null;
      pauseButton.disabled = true;
      pauseButton.textContent = "暂停";
      resetButton.disabled = true;
      if (currentScene) {
        document.getElementById("hud-stab").textContent = "原始摆放";
        document.getElementById("hud-pen").textContent = "几何查看";
      }
      if (selectionHelper && loadedRoot) selectionHelper.update();
      dropButton.disabled = !currentScene?.gravity || !loadedRoot;
      bboxGroup.visible = false;
      document.getElementById("btn-bbox").classList.remove("active");
    }

    function colliderShape(spec) {
      return new CANNON.ConvexPolyhedron({
        vertices: spec.vertices.map(value => new CANNON.Vec3(...value)),
        faces: spec.faces
      });
    }

    dropButton.addEventListener("click", () => {
      resetGravity();
      const data = currentScene.gravity;
      if (!loadedRoot || !data) return;
      gravityWorld = new CANNON.World({gravity: new CANNON.Vec3(0, -9.81, 0)});
      gravityWorld.allowSleep = true;
      gravityWorld.solver.iterations = 30;
      gravityWorld.defaultContactMaterial.friction = .6;
      gravityWorld.defaultContactMaterial.restitution = 0;
      gravityWorld.addBody(new CANNON.Body({
        mass: 0, shape: colliderShape(data.support),
        position: new CANNON.Vec3(...data.support.center)
      }));
      for (const spec of data.bodies) {
        const node = loadedRoot.children.find(child => child.name === spec.name);
        if (!node) continue;
        const center = new THREE.Vector3(...spec.collider.center);
        const body = new CANNON.Body({
          mass: spec.mass, shape: colliderShape(spec.collider),
          position: new CANNON.Vec3(center.x, center.y + .04, center.z),
          linearDamping: .35, angularDamping: .5,
          sleepSpeedLimit: .025, sleepTimeLimit: .7
        });
        body.allowSleep = true;
        gravityWorld.addBody(body);
        gravityItems.push({
          node, body, center,
          position: node.position.clone(), quaternion: node.quaternion.clone(), scale: node.scale.clone()
        });
      }
      gravityRunning = true;
      document.getElementById("hud-stab").textContent = "重力预览";
      document.getElementById("hud-pen").textContent = "凸包碰撞近似";
      gravityClock.getDelta();
      pauseButton.disabled = false;
      resetButton.disabled = false;
      statusToast.textContent = "重力预览 · 从椅面上方 4 厘米落下，采用凸包近似碰撞";
    });

    pauseButton.addEventListener("click", () => {
      gravityRunning = !gravityRunning;
      gravityClock.getDelta();
      pauseButton.textContent = gravityRunning ? "暂停" : "继续";
    });
    resetButton.addEventListener("click", () => {
      resetGravity();
      statusToast.textContent = "已恢复原始摆放";
    });

    function stepGravity() {
      const dt = Math.min(gravityClock.getDelta(), .05);
      if (!gravityWorld || !gravityRunning) return;
      gravityWorld.step(1 / 120, dt, 6);
      for (const item of gravityItems) {
        const q = new THREE.Quaternion(
          item.body.quaternion.x, item.body.quaternion.y, item.body.quaternion.z, item.body.quaternion.w
        );
        const translation = new THREE.Vector3(
          item.body.position.x, item.body.position.y, item.body.position.z
        ).sub(item.center.clone().applyQuaternion(q));
        item.node.quaternion.copy(q).multiply(item.quaternion);
        item.node.position.copy(item.position).applyQuaternion(q).add(translation);
      }
      if (selectionHelper) selectionHelper.update();
    }

