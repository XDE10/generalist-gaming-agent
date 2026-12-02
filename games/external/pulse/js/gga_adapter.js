/* GGA adapter for the unmodified PULSE game source. */
(function () {
  function activePlayer() {
    if (!window.game || !Array.isArray(window.game.entities)) return null;
    return window.game.entities.find(function (entity) {
      return entity && entity.position && typeof entity.lives === "number";
    }) || null;
  }
  window.__GGA_BENCH__ = {
    getScore: function () { return Number(window.game && window.game.score || 0); },
    getBestScore: function () {
      try { return Number(window.game && window.game.getHiScore ? window.game.getHiScore() : 0); }
      catch (_) { return 0; }
    },
    getPhase: function () {
      if (!window.$ || window.$.activeScene < 0) return "loading";
      if (window.$.activeScene === 0) return "menu";
      if (window.game && window.game.gameOver) return "terminal";
      return "playing";
    },
    isDead: function () { return !!(window.game && window.game.gameOver); },
    getHealth: function () { var p = activePlayer(); return p ? Number(p.lives) : null; },
    getHeroPos: function () { var p = activePlayer(); return p ? [Number(p.position.x), Number(p.position.y)] : null; },
    getMetadata: function () {
      return {id:"w10_pulse",title:"PULSE",viewport:[window.$ ? window.$.width : 0,window.$ ? window.$.height : 0],source:"js13kGames/pulse",source_sha:"14d871211aab320df1d3c1e781d17590c289473d"};
    }
  };
})();
