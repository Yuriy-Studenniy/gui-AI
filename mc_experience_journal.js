'use strict'

const crypto = require('crypto')
const fs = require('fs')
const path = require('path')

class MinecraftExperienceJournal {
  constructor(filePath, options = {}) {
    if (!filePath) throw new Error('A journal file path is required')
    this.filePath = path.resolve(filePath)
    this.bufferLimit = Math.max(10, Math.min(Number(options.bufferLimit) || 250, 2000))
    this.journalId = crypto.randomUUID()
    this.sequence = 0
    this.events = []
    this.lastPersistError = null
    this._load()
  }

  _load() {
    try {
      if (!fs.existsSync(this.filePath)) return
      const raw = fs.readFileSync(this.filePath, 'utf8')
      const data = JSON.parse(raw)
      if (!data || typeof data !== 'object' || !Array.isArray(data.events)) {
        throw new Error('Invalid Minecraft experience journal format')
      }
      if (typeof data.journal_id === 'string' && data.journal_id.trim()) {
        this.journalId = data.journal_id
      }
      this.sequence = Math.max(0, Number(data.sequence) || 0)
      this.events = data.events
        .filter(item => item && typeof item === 'object' &&
          Number.isInteger(Number(item.sequence)) &&
          typeof item.event_id === 'string' &&
          typeof item.event_type === 'string' &&
          typeof item.session_id === 'string')
        .slice(-this.bufferLimit)
      if (this.events.length) {
        this.sequence = Math.max(
          this.sequence,
          ...this.events.map(item => Number(item.sequence) || 0)
        )
      }
    } catch (error) {
      this.lastPersistError = error
      this.journalId = crypto.randomUUID()
      this.sequence = 0
      this.events = []
    }
  }

  _persist() {
    const directory = path.dirname(this.filePath)
    const temporary = this.filePath + '.tmp'
    const payload = JSON.stringify({
      version: 1,
      journal_id: this.journalId,
      sequence: this.sequence,
      events: this.events
    })
    try {
      fs.mkdirSync(directory, { recursive: true })
      fs.writeFileSync(temporary, payload, { encoding: 'utf8', mode: 0o600 })
      fs.renameSync(temporary, this.filePath)
      this.lastPersistError = null
      return true
    } catch (error) {
      this.lastPersistError = error
      try {
        if (fs.existsSync(temporary)) fs.unlinkSync(temporary)
      } catch (_) {}
      return false
    }
  }

  record(eventType, details = {}, sessionId) {
    const session = String(sessionId || '').trim()
    const kind = String(eventType || '').trim()
    if (!session) throw new Error('A gameplay session ID is required')
    if (!kind) throw new Error('An experience event type is required')

    const sequence = ++this.sequence
    const event = {
      sequence,
      session_id: session,
      event_id: session + ':' + sequence,
      event_type: kind,
      occurred_at: new Date().toISOString(),
      details: details && typeof details === 'object' && !Array.isArray(details)
        ? details
        : {}
    }
    this.events.push(event)
    if (this.events.length > this.bufferLimit) {
      this.events.splice(0, this.events.length - this.bufferLimit)
    }
    const persisted = this._persist()
    return { ...event, persisted }
  }

  read(options = {}) {
    const requestedJournal = String(options.journalId || '').trim()
    const sessionChanged = Boolean(requestedJournal && requestedJournal !== this.journalId)
    const afterRaw = String(options.after === undefined ? 'latest' : options.after)
    let after = afterRaw === 'latest'
      ? this.sequence
      : Math.max(0, Number.parseInt(afterRaw, 10) || 0)
    if (sessionChanged) after = 0

    const limit = Math.max(1, Math.min(Number(options.limit) || 50, 100))
    const earliest = this.events.length
      ? Number(this.events[0].sequence)
      : this.sequence + 1
    const overflow = after < earliest - 1
    const events = this.events
      .filter(event => Number(event.sequence) > after)
      .slice(0, limit)
      .map(event => JSON.parse(JSON.stringify(event)))
    const nextCursor = events.length
      ? Number(events[events.length - 1].sequence)
      : after

    return {
      journal_id: this.journalId,
      session_id: this.journalId,
      latest_cursor: this.sequence,
      earliest_cursor: earliest,
      overflow,
      events,
      next_cursor: nextCursor
    }
  }
}

module.exports = { MinecraftExperienceJournal }
