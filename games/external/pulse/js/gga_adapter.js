/* GGA adapter for the otherwise unmodified PULSE game source. */
(function () {
  "use strict";
  // Bench scores belong to this page session, never to the upstream saved leaderboard.
  var best = 0;
  function score() {
    var value = Number(window.game && window.game.score || 0);
    return Number.isFinite(value) ? value : 0;
  }
  function noteScore() { best = Math.max(best, score()); return best; }
  // Observe every completed game update so a retry cannot erase an unread peak.
  if (window.game && typeof window.game.addListener === "function") {
    window.game.addListener("update", noteScore);
  }
  function phase() {
    if (!window.$ || window.$.activeScene < 0) return "loading";
    if (window.$.activeScene === 0) return "menu";
    if (window.game && window.game.gameOver) return "terminal";
    return "playing";
  }
  function activePlayer() {
    if (!window.game || !Array.isArray(window.game.entities)) return null;
    return window.game.entities.find(function (entity) {
      return entity && entity.position && typeof entity.lives === "number";
    }) || null;
  }
  window.__GGA_BENCH__ = {
    getScore: score,
    getBestScore: noteScore,
    getPhase: function () { var p = phase(); return p === "terminal" ? "gameover" : p; },
    isDead: function () { return phase() === "terminal"; },
    getHealth: function () { var p = activePlayer(); return p ? Number(p.lives) : null; },
    getHeroPos: function () { var p = activePlayer(); return p ? [Number(p.position.x), Number(p.position.y)] : null; },
    getMetadata: function () {
      return {id:"w10_pulse",title:"PULSE",seed_id:"W10_PULSE",human_reference:100,viewport:[window.$ ? window.$.width : 0,window.$ ? window.$.height : 0],source:"js13kGames/pulse",source_sha:"14d871211aab320df1d3c1e781d17590c289473d"};
    }
  };
})();
